import Foundation
@preconcurrency import MLX
@preconcurrency import MLXAudioCore

/// Decodes Breeze codec frames to audio while they are still being generated.
///
/// Create one with ``BreezeTTSModel/makeStreamingDecoder(chunkFrames:)``, pass
/// it frames with ``append(frames:)`` as a ``BreezeGenerator`` produces them,
/// and call ``finish()`` after the last frame. Each call returns only samples
/// that no later frame can change, so the caller can play them at once.
///
/// The Breeze codec decoder is causal: a frame's samples depend on that frame
/// and earlier ones, never later ones. So the decoder carries each layer's
/// left context (convolution inputs, transposed-convolution overlap, and
/// transformer KV caches) from one call to the next instead of decoding the
/// whole list again.
///
/// Frames are decoded in fixed groups of ``chunkFrames``: ``append(frames:)``
/// decodes each complete group and keeps the rest for later, and ``finish()``
/// decodes the remainder. Because the groups depend only on the order of the
/// frames, the concatenated output for a frame list is the same whichever way
/// the frames are split across calls.
///
/// Each decoder owns its state, so several decoders made from one model can be
/// used in any interleaving, each producing what it would produce alone. A
/// decoder is not thread-safe: use it from one task at a time.
///
/// The streamed audio matches ``BreezeTTSModel/decode(frames:)`` up to
/// floating-point rounding for up to 300 frames (24 seconds), the length that
/// `decode(frames:)` decodes in one pass. Beyond that, `decode(frames:)`
/// restarts the codec with 25 frames of left context every 300 frames, a
/// memory bound inherited from upstream, so it differs from the streamed
/// audio. Streaming keeps the codec's full causal context with bounded memory
/// (the codec attends over a fixed window), so for long utterances the
/// streamed audio is the reference output.
public final class BreezeStreamingDecoder {
    /// The number of frames decoded together. The first samples are available
    /// once this many frames have been appended.
    public let chunkFrames: Int
    /// The number of samples each frame decodes to.
    public let samplesPerFrame: Int
    /// Frames passed to ``append(frames:)`` so far.
    public private(set) var appendedFrameCount = 0
    /// Frames whose samples have been returned so far.
    public private(set) var decodedFrameCount = 0
    /// True once ``finish()`` has been called.
    public private(set) var isFinished = false

    private let decoder: Qwen3TTSSpeechTokenizerDecoder
    private let numCodebooks: Int
    private let codebookSize: Int
    private var pendingFrames: [[Int32]] = []
    private var state: Qwen3TTSDecoderStreamingState?

    /// Whether the decoder has released its codec state and pending frames.
    var hasReleasedState: Bool { state == nil && pendingFrames.isEmpty }

    init(tokenizer: Qwen3TTSSpeechTokenizer, numCodebooks: Int, chunkFrames: Int) {
        self.decoder = tokenizer.decoder
        self.numCodebooks = numCodebooks
        self.codebookSize = tokenizer.decoder.config.codebookSize
        self.chunkFrames = chunkFrames
        self.samplesPerFrame = tokenizer.decodeUpsampleRate
        self.state = Qwen3TTSDecoderStreamingState()
    }

    /// Adds frames, such as those returned by ``BreezeGenerator/step()``, and
    /// returns the samples of every complete group of ``chunkFrames`` frames
    /// not yet decoded: a mono waveform at the model's sample rate, empty
    /// when no group is complete.
    ///
    /// Throws, and keeps none of `frames`, unless every frame has one code
    /// per codebook and every code is a valid codec token, in
    /// `0 ..< codebookSize`.
    public func append(frames: [[Int32]]) throws -> MLXArray {
        guard !isFinished else {
            throw AudioGenerationError.invalidInput("This Breeze streaming decoder has finished")
        }
        guard frames.allSatisfy({ $0.count == numCodebooks }) else {
            throw AudioGenerationError.invalidInput("Each Breeze frame needs \(numCodebooks) codes")
        }
        let codebookSize = Int32(self.codebookSize)
        guard frames.allSatisfy({ $0.allSatisfy { $0 >= 0 && $0 < codebookSize } }) else {
            throw AudioGenerationError.invalidInput("Breeze codes must be in 0..<\(codebookSize)")
        }
        pendingFrames.append(contentsOf: frames)
        appendedFrameCount += frames.count

        var chunks = [MLXArray]()
        while pendingFrames.count >= chunkFrames {
            chunks.append(decode(Array(pendingFrames.prefix(chunkFrames))))
            pendingFrames.removeFirst(chunkFrames)
        }
        return joined(chunks)
    }

    /// Decodes the frames left over from ``append(frames:)``, returns their
    /// samples, and releases the decoder's state. Later calls return an empty
    /// waveform.
    public func finish() throws -> MLXArray {
        guard !isFinished else { return MLXArray.zeros([0]) }
        let remaining = pendingFrames
        let samples = remaining.isEmpty ? MLXArray.zeros([0]) : decode(remaining)
        isFinished = true
        pendingFrames = []
        state = nil
        return samples
    }

    private func decode(_ frames: [[Int32]]) -> MLXArray {
        guard let state else { return MLXArray.zeros([0]) }
        let codes = MLXArray(frames.flatMap { $0 })
            .reshaped([1, frames.count, numCodebooks])
        let decoderCodes = codes.transposed(0, 2, 1)
        let samples = decoder.streamingStep(decoderCodes, state: state).reshaped([-1])
        // Evaluate the carried state with the samples so that it does not
        // accumulate a graph across calls.
        eval([samples] + state.arrays)
        decodedFrameCount += frames.count
        return samples
    }

    private func joined(_ chunks: [MLXArray]) -> MLXArray {
        switch chunks.count {
        case 0: return MLXArray.zeros([0])
        case 1: return chunks[0]
        default: return concatenated(chunks, axis: 0)
        }
    }
}
