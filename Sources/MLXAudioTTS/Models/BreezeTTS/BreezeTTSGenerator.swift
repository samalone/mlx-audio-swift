import Foundation
@preconcurrency import MLX
@preconcurrency import MLXAudioCore

/// Generates Breeze codec frames one at a time.
///
/// Create one with ``BreezeTTSModel/makeGenerator(text:instruction:refAudio:refText:parameters:cfgScale:)``,
/// then call ``step()`` until it returns `nil`. Each call produces exactly one
/// codec frame: one token for each of the model's codebooks.
///
/// A generator owns its backbone KV caches and its sampler, and a seeded
/// sampler keeps its own random state rather than using MLX's global one. So
/// several generators made from one model can be stepped in any interleaving,
/// and each produces the codes it would produce alone.
///
/// Stepping does not decode audio. Pass ``frames`` to
/// ``BreezeTTSModel/decode(frames:)`` for a waveform, or pass each frame to a
/// ``BreezeStreamingDecoder`` to decode while stepping.
///
/// A generator is not thread-safe: step it from one task at a time.
public final class BreezeGenerator {
    /// Why a generator stopped.
    public enum FinishReason: Sendable, Equatable {
        /// The model ended the speech.
        case endOfSpeech
        /// The generator produced ``BreezeGenerator/maxFrames`` frames, so
        /// the speech may be cut short.
        case maxFrames
    }

    /// Tokens per frame, one for each codebook.
    public let numCodebooks: Int
    /// The most frames this generator produces (`parameters.maxTokens`).
    public let maxFrames: Int
    /// The length of the conditional prompt, in backbone positions.
    public let promptTokenCount: Int
    /// The frames generated so far, in order. Each has ``numCodebooks`` codes.
    public private(set) var frames: [[Int32]] = []
    /// Why generation stopped, or `nil` while it can continue.
    public private(set) var finishReason: FinishReason?
    /// True once ``finishReason`` is set.
    public var isFinished: Bool { finishReason != nil }

    /// What stepping needs, released when the generator finishes so that a
    /// generator kept only for its ``frames`` does not hold its KV caches.
    private struct State {
        let sampler: TopPSampler?
        let conditionalCache: [KVCache]
        let unconditionalCache: [KVCache]?
        var conditionalHidden: MLXArray
        var unconditionalHidden: MLXArray?
    }

    private let model: BreezeTTSModel
    private let cfgScale: Float
    private let repetitionPenalty: Float
    private var state: State?

    /// Whether the generator has released its caches and hidden states.
    var hasReleasedState: Bool { state == nil }

    /// Prefills the backbone with the prompts. `unconditionalPrompt` enables
    /// classifier-free guidance at `cfgScale`. With `prepared`, both prompts
    /// continue the prepared prefix, whose keys and values each cache copies.
    init(
        model: BreezeTTSModel,
        prepared: BreezePreparedPrompt? = nil,
        conditionalPrompt: MLXArray,
        unconditionalPrompt: MLXArray?,
        parameters: GenerateParameters,
        cfgScale: Float
    ) {
        self.model = model
        self.numCodebooks = model.config.numCodebooks
        self.maxFrames = parameters.maxTokens ?? 750
        self.promptTokenCount = (prepared?.tokenCount ?? 0) + conditionalPrompt.dim(1)
        self.cfgScale = cfgScale
        self.repetitionPenalty = parameters.repetitionPenalty ?? 1
        let sampler = parameters.temperature > 0
            ? TopPSampler(
                temperature: parameters.temperature,
                topP: parameters.topP,
                topK: min(parameters.topK, model.config.codecVocabSize),
                minP: parameters.minP,
                seed: parameters.seed
            )
            : nil

        let backbone = model.backboneModel
        let makeCache = { prepared?.makeCache() ?? backbone.makeCache() }
        let conditionalCache = makeCache()
        let conditionalHidden = backbone(inputEmbeddings: conditionalPrompt, cache: conditionalCache)[0..., -1, 0...]
        let unconditionalCache = unconditionalPrompt.map { _ in makeCache() }
        var unconditionalHidden: MLXArray?
        if let unconditionalPrompt, let unconditionalCache {
            unconditionalHidden = backbone(inputEmbeddings: unconditionalPrompt, cache: unconditionalCache)[0..., -1, 0...]
        }
        eval(conditionalHidden)
        if let unconditionalHidden { eval(unconditionalHidden) }
        state = State(
            sampler: sampler,
            conditionalCache: conditionalCache,
            unconditionalCache: unconditionalCache,
            conditionalHidden: conditionalHidden,
            unconditionalHidden: unconditionalHidden
        )
    }

    /// Generates the next frame and returns its codes, or returns `nil` once
    /// the speech has ended.
    ///
    /// The model ends the speech by sampling end-of-speech in place of a
    /// frame; that call returns `nil` and sets ``finishReason`` to
    /// `.endOfSpeech`. A generator also finishes after its ``maxFrames``-th
    /// frame, which is returned, with ``finishReason`` set to `.maxFrames`;
    /// the next call returns `nil`.
    @discardableResult
    public func step() -> [Int32]? {
        guard var state else { return nil }
        let config = model.config

        var logits = model.lmHead(state.conditionalHidden)
        if let unconditionalHidden = state.unconditionalHidden {
            let unconditioned = model.lmHead(unconditionalHidden)
            logits = unconditioned + cfgScale * (logits - unconditioned)
        }
        // The penalty covers the whole first-codebook history, as in the
        // Python reference; `repetitionContextSize` is deliberately unused.
        logits = model.applyRepetitionPenalty(
            logits,
            generatedTokens: frames.map { Int($0[0]) },
            penalty: repetitionPenalty
        )
        logits = model.maskReservedTokens(logits, allowsEOS: true)
        let first = model.sample(logits, sampler: state.sampler)
        if first == config.audioVocabSize {
            finish(.endOfSpeech)
            return nil
        }

        let frame = model.depthTokens(
            first: first,
            conditionalHidden: state.conditionalHidden,
            unconditionalHidden: state.unconditionalHidden,
            cfgScale: cfgScale,
            sampler: state.sampler
        )
        frames.append(frame)
        if frames.count >= maxFrames {
            // No later frame will read the backbone, so skip feeding it this one.
            finish(.maxFrames)
            return frame
        }

        let backbone = model.backboneModel
        let codebooks = MLXArray(frame).reshaped([1, 1, numCodebooks])
        state.conditionalHidden = backbone(inputIDs: codebooks, cache: state.conditionalCache)[0..., -1, 0...]
        if let cache = state.unconditionalCache {
            state.unconditionalHidden = backbone(inputIDs: codebooks, cache: cache)[0..., -1, 0...]
        }
        eval(state.conditionalHidden)
        if let unconditionalHidden = state.unconditionalHidden { eval(unconditionalHidden) }
        self.state = state
        return frame
    }

    private func finish(_ reason: FinishReason) {
        finishReason = reason
        state = nil
    }
}

/// A voice-cloning reference prepared for many generations: its codec codes
/// and the backbone's keys and values after the prompt prefix it determines.
///
/// Make one with ``BreezeTTSModel/preparePrompt(refAudio:refText:)`` and pass
/// it to ``BreezeTTSModel/makeGenerator(text:instruction:prepared:parameters:cfgScale:)``.
///
/// A prepared prompt is immutable, so any number of generators can be made
/// from it and stepped in any interleaving. Like the model, use it only on
/// the thread that runs MLX work; it may be released from any thread.
///
/// It saves compute, not memory per generator. A generator holds no
/// reference to the prepared prompt: it copies the prefix's keys and values
/// into caches of its own, rounded up to a multiple of 256 positions, and
/// into two sets of caches when it uses classifier-free guidance. The
/// prepared prompt's own memory (``byteCount``) is released when the last
/// reference to it goes away.
public final class BreezePreparedPrompt: @unchecked Sendable {
    /// The reference clip's codec codes, shaped `[1, frames, numCodebooks]`.
    public let referenceCodes: MLXArray
    /// The length of the prepared prefix, in backbone positions: the
    /// reference transcript, one position per reference codec frame, and an
    /// end-of-speech frame.
    public let tokenCount: Int

    weak var model: BreezeTTSModel?
    /// Each backbone layer's keys and values after the prefix, exactly
    /// ``tokenCount`` positions long. No cache ever holds these arrays, so
    /// no cache update can write to them.
    private let layers: [(keys: MLXArray, values: MLXArray)]

    init(
        model: BreezeTTSModel,
        referenceCodes: MLXArray,
        tokenCount: Int,
        layers: [(keys: MLXArray, values: MLXArray)]
    ) {
        self.model = model
        self.referenceCodes = referenceCodes
        self.tokenCount = tokenCount
        self.layers = layers
    }

    /// The bytes held by the prepared keys, values and codes.
    public var byteCount: Int {
        layers.reduce(referenceCodes.nbytes) { $0 + $1.keys.nbytes + $1.values.nbytes }
    }

    /// The prepared keys and values themselves, for tests.
    var keyValueArrays: [MLXArray] {
        layers.flatMap { [$0.keys, $0.values] }
    }

    /// New backbone caches holding a copy of the prefix, at offset
    /// ``tokenCount``.
    ///
    /// Each cache gets its keys and values through `update`, which writes
    /// them into a buffer the cache allocates itself. The caches therefore
    /// never hold the prepared arrays, and nothing a cache does later, such
    /// as trimming and overwriting, can change them.
    func makeCache() -> [KVCache] {
        layers.map { layer in
            let cache = KVCacheSimple()
            _ = cache.update(keys: layer.keys, values: layer.values)
            precondition(cache.offset == tokenCount, "A prepared Breeze cache must start after the prefix")
            return cache
        }
    }
}
