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
/// ``BreezeTTSModel/decode(frames:)`` for a waveform.
///
/// A generator is not thread-safe: step it from one task at a time.
public final class BreezeGenerator {
    /// Tokens per frame, one for each codebook.
    public let numCodebooks: Int
    /// The most frames this generator produces (`parameters.maxTokens`).
    public let maxFrames: Int
    /// The length of the conditional prompt, in backbone positions.
    public let promptTokenCount: Int
    /// The frames generated so far, in order. Each has ``numCodebooks`` codes.
    public private(set) var frames: [[Int32]] = []
    /// True once the model has ended the speech or ``maxFrames`` frames exist.
    public private(set) var isFinished = false

    private let model: BreezeTTSModel
    private let cfgScale: Float
    private let repetitionPenalty: Float
    private let sampler: TopPSampler?
    private let conditionalCache: [KVCache]
    private let unconditionalCache: [KVCache]?
    private var conditionalHidden: MLXArray
    private var unconditionalHidden: MLXArray?

    /// Prefills the backbone with the prompts. `unconditionalPrompt` enables
    /// classifier-free guidance at `cfgScale`.
    init(
        model: BreezeTTSModel,
        conditionalPrompt: MLXArray,
        unconditionalPrompt: MLXArray?,
        parameters: GenerateParameters,
        cfgScale: Float
    ) {
        self.model = model
        self.numCodebooks = model.config.numCodebooks
        self.maxFrames = parameters.maxTokens ?? 750
        self.promptTokenCount = conditionalPrompt.dim(1)
        self.cfgScale = cfgScale
        self.repetitionPenalty = parameters.repetitionPenalty ?? 1
        self.sampler = parameters.temperature > 0
            ? TopPSampler(
                temperature: parameters.temperature,
                topP: parameters.topP,
                topK: min(parameters.topK, model.config.codecVocabSize),
                minP: parameters.minP,
                seed: parameters.seed
            )
            : nil

        let backbone = model.backboneModel
        conditionalCache = backbone.makeCache()
        conditionalHidden = backbone(inputEmbeddings: conditionalPrompt, cache: conditionalCache)[0..., -1, 0...]
        if let unconditionalPrompt {
            let cache = backbone.makeCache()
            unconditionalCache = cache
            unconditionalHidden = backbone(inputEmbeddings: unconditionalPrompt, cache: cache)[0..., -1, 0...]
        } else {
            unconditionalCache = nil
            unconditionalHidden = nil
        }
        eval(conditionalHidden)
        if let unconditionalHidden { eval(unconditionalHidden) }
    }

    /// Generates the next frame and returns its codes, or returns `nil` once
    /// the speech has ended.
    ///
    /// The model ends the speech by sampling end-of-speech in place of a
    /// frame; that call returns `nil`. A generator also finishes after its
    /// ``maxFrames``-th frame, which is returned, and the next call returns `nil`.
    @discardableResult
    public func step() -> [Int32]? {
        guard !isFinished else { return nil }
        let config = model.config

        var logits = model.lmHead(conditionalHidden)
        if let unconditionalHidden {
            let unconditioned = model.lmHead(unconditionalHidden)
            logits = unconditioned + cfgScale * (logits - unconditioned)
        }
        logits = model.applyRepetitionPenalty(
            logits,
            generatedTokens: frames.map { Int($0[0]) },
            penalty: repetitionPenalty
        )
        logits = model.maskReservedTokens(logits, allowsEOS: true)
        let first = model.sample(logits, sampler: sampler)
        if first == config.audioVocabSize {
            isFinished = true
            return nil
        }

        let frame = model.depthTokens(
            first: first,
            conditionalHidden: conditionalHidden,
            unconditionalHidden: unconditionalHidden,
            cfgScale: cfgScale,
            sampler: sampler
        )
        frames.append(frame)
        if frames.count >= maxFrames {
            // No later frame will read the backbone, so skip feeding it this one.
            isFinished = true
            return frame
        }

        let backbone = model.backboneModel
        let codebooks = MLXArray(frame).reshaped([1, 1, numCodebooks])
        conditionalHidden = backbone(inputIDs: codebooks, cache: conditionalCache)[0..., -1, 0...]
        if let unconditionalCache {
            unconditionalHidden = backbone(inputIDs: codebooks, cache: unconditionalCache)[0..., -1, 0...]
        }
        eval(conditionalHidden)
        if let unconditionalHidden { eval(unconditionalHidden) }
        return frame
    }
}
