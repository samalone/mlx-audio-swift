import Foundation
import HuggingFace
@preconcurrency import MLX
@preconcurrency import MLXAudioCore
import MLXNN
import Tokenizers

public final class BreezeTTSModel: Module, SpeechGenerationModel, @unchecked Sendable {
    let config: BreezeTTSConfig
    @ModuleInfo(key: "lm_head") var lmHead: Linear
    @ModuleInfo(key: "embed_text_tokens") var embedTextTokens: Embedding
    @ModuleInfo(key: "backbone_model") var backboneModel: BreezeBackbone
    @ModuleInfo(key: "depth_decoder") var depthDecoder: BreezeDepthDecoder
    @ModuleInfo(key: "text_encoder") var textEncoder: BreezeTTSTextEncoder
    @ModuleInfo(key: "text_encoder_proj") var textEncoderProjection: Linear

    var tokenizer: Tokenizers.Tokenizer?
    var audioTokenizer: Qwen3TTSSpeechTokenizer?

    public var sampleRate: Int { config.sampleRate }

    /// Classifier-free guidance scale, applied only when an instruction
    /// (`voice`) is given. `1` disables guidance and skips the unconditional
    /// pass. Must be finite.
    ///
    /// This is the default for `generate`, `generateStream`, and
    /// ``makeGenerator(text:instruction:refAudio:refText:parameters:cfgScale:)``
    /// calls that pass no scale. Each call reads it once, when it is made. Code
    /// that shares one model between concurrent generations should pass
    /// `cfgScale` to `makeGenerator` rather than change this property.
    ///
    /// The default of 4 is the scale this port has always used. The Python
    /// reference defaults to no guidance (`cfg_scale=None`).
    public var cfgScale: Float = 4

    public var defaultGenerationParameters: GenerateParameters {
        GenerateParameters(
            maxTokens: 750,
            temperature: 0.9,
            topP: 1,
            topK: 50,
            repetitionPenalty: 1
        )
    }

    init(config: BreezeTTSConfig) {
        self.config = config
        _lmHead.wrappedValue = Linear(
            config.backboneConfig.hiddenSize,
            config.audioVocabSize + 1,
            bias: false
        )
        _embedTextTokens.wrappedValue = Embedding(
            embeddingCount: config.textVocabSize,
            dimensions: config.backboneConfig.hiddenSize
        )
        _backboneModel.wrappedValue = BreezeBackbone(config: config)
        _depthDecoder.wrappedValue = BreezeDepthDecoder(config: config.depthDecoderConfig)
        _textEncoder.wrappedValue = BreezeTTSTextEncoder(config: config.textEncoderConfig)
        _textEncoderProjection.wrappedValue = Linear(
            config.textEncoderConfig.hiddenSize,
            config.backboneConfig.hiddenSize,
            bias: false
        )
    }

    static func promptText(text: String, instruction: String?) -> String {
        guard let instruction, !instruction.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            return "[S0]\(text)"
        }
        return "[S0]<ins_bos>\(instruction)<ins_eos>\(text)"
    }

    /// Whether generation runs the unconditional pass for classifier-free
    /// guidance, matching the Python reference's
    /// `bool(instruct) and cfg_scale not in (None, 1.0)`.
    static func usesGuidance(instruction: String?, cfgScale: Float) -> Bool {
        instruction?.isEmpty == false && cfgScale != 1
    }

    static func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        var result = weights.filter { key, _ in
            !key.hasPrefix("codec_model.")
                && !key.hasSuffix(".initialized")
                && !key.contains("rotary_emb.inv_freq")
        }
        let depthKey = "depth_decoder.model.embed_tokens.weight"
        let backboneKey = "backbone_model.embed_tokens.embed_audio_tokens.weight"
        if let tied = result[depthKey] {
            result[backboneKey] = tied
        }
        return result
    }

    public func generate(
        text: String,
        voice: String?,
        refAudio: MaterializedArray?,
        refText: String?,
        language: String?,
        generationParameters: GenerateParameters
    ) async throws -> MaterializedArray {
        _ = language
        return try generateAudio(
            text: text,
            instruction: voice,
            refAudio: refAudio,
            refText: refText,
            parameters: generationParameters,
            cfgScale: cfgScale
        ).audio.materialized()
    }

    public func generateStream(
        text: String,
        voice: String?,
        refAudio: MaterializedArray?,
        refText: String?,
        language: String?,
        generationParameters: GenerateParameters
    ) -> AsyncThrowingStream<AudioGeneration, Error> {
        _ = language
        // Read now, not when the task runs, so a later change to the
        // property cannot affect this generation.
        let cfgScale = self.cfgScale
        return AsyncThrowingStream { continuation in
            let task = Task { [weak self] in
                guard let self else {
                    continuation.finish()
                    return
                }
                do {
                    let result = try generateAudio(
                        text: text,
                        instruction: voice,
                        refAudio: refAudio,
                        refText: refText,
                        parameters: generationParameters,
                        cfgScale: cfgScale,
                        onToken: { continuation.yield(.token($0)) }
                    )
                    continuation.yield(.info(result.info))
                    continuation.yield(.audio(result.audio))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { @Sendable _ in task.cancel() }
        }
    }

    /// Streams audio in chunks of `streamingInterval` seconds, as the Python
    /// reference does with `stream=True`: a ``BreezeStreamingDecoder`` decodes
    /// each chunk as soon as its frames are generated, and a last audio event
    /// holds the rest, if any. The info event comes after all the audio. Concatenated,
    /// the audio events match ``decode(frames:)`` up to floating-point
    /// rounding for up to 300 frames; see ``BreezeStreamingDecoder``.
    ///
    /// The overload without `streamingInterval` yields one audio event holding
    /// the whole utterance decoded by ``decode(frames:)``.
    public func generateStream(
        text: String,
        voice: String?,
        refAudio: MaterializedArray?,
        refText: String?,
        language: String?,
        generationParameters: GenerateParameters,
        streamingInterval: Double
    ) -> AsyncThrowingStream<AudioGeneration, Error> {
        _ = language
        let cfgScale = self.cfgScale
        return AsyncThrowingStream { continuation in
            let task = Task { [weak self] in
                guard let self else {
                    continuation.finish()
                    return
                }
                do {
                    let samplesPerFrame = try streamingSamplesPerFrame()
                    let intervalFrames = streamingInterval * Double(sampleRate) / Double(samplesPerFrame)
                    // Rejects NaN, infinities, and values too large to convert to Int.
                    guard streamingInterval.isFinite, streamingInterval > 0,
                          intervalFrames < Double(Int.max) else {
                        throw AudioGenerationError.invalidInput("streamingInterval must be positive and finite")
                    }
                    let chunkFrames = max(1, Int(intervalFrames))
                    let result = try generateAudio(
                        text: text,
                        instruction: voice,
                        refAudio: refAudio,
                        refText: refText,
                        parameters: generationParameters,
                        cfgScale: cfgScale,
                        streamingChunkFrames: chunkFrames,
                        onToken: { continuation.yield(.token($0)) },
                        onAudioChunk: { continuation.yield(.audio($0)) }
                    )
                    // The rest of the audio comes before the info event, so a
                    // consumer that stops at the info event has all of it.
                    if result.audio.size > 0 {
                        continuation.yield(.audio(result.audio))
                    }
                    continuation.yield(.info(result.info))
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { @Sendable _ in task.cancel() }
        }
    }

    private struct GenerationResult {
        /// The whole waveform, or when streaming, the samples not yet passed
        /// to `onAudioChunk`.
        let audio: MLXArray
        let info: AudioGenerationInfo
    }

    private func generateAudio(
        text: String,
        instruction: String?,
        refAudio: MLXArray?,
        refText: String?,
        parameters: GenerateParameters,
        cfgScale: Float,
        streamingChunkFrames: Int? = nil,
        onToken: ((Int) -> Void)? = nil,
        onAudioChunk: ((MLXArray) -> Void)? = nil
    ) throws -> GenerationResult {
        let started = Date()
        let generator = try makeGenerator(
            text: text,
            instruction: instruction,
            refAudio: refAudio,
            refText: refText,
            parameters: parameters,
            cfgScale: cfgScale
        )
        let streamingDecoder = try streamingChunkFrames.map { try makeStreamingDecoder(chunkFrames: $0) }
        let prefillTime = Date().timeIntervalSince(started)

        while true {
            if Task.isCancelled { throw CancellationError() }
            guard let frame = generator.step() else { break }
            onToken?(Int(frame[0]))
            if let streamingDecoder {
                let samples = try streamingDecoder.append(frames: [frame])
                if samples.size > 0 { onAudioChunk?(samples) }
            }
        }

        let audio = try streamingDecoder?.finish() ?? decode(frames: generator.frames)
        eval(audio)

        let frameCount = generator.frames.count
        let totalTime = Date().timeIntervalSince(started)
        let generationTime = max(totalTime - prefillTime, 0)
        return GenerationResult(
            audio: audio,
            info: AudioGenerationInfo(
                promptTokenCount: generator.promptTokenCount,
                generationTokenCount: frameCount,
                prefillTime: prefillTime,
                generateTime: generationTime,
                tokensPerSecond: Double(frameCount) / max(generationTime, 0.001),
                peakMemoryUsage: Double(Memory.peakMemory) / 1_000_000_000
            )
        )
    }

    /// Starts a step-wise generation and prefills its prompt.
    ///
    /// Call ``BreezeGenerator/step()`` on the result to produce one codec frame
    /// at a time, and ``decode(frames:)`` to turn frames into audio. The
    /// arguments mean what they mean for `generate`, where `instruction` is
    /// `generate`'s `voice`.
    ///
    /// - Parameters:
    ///   - parameters: Sampling settings; `nil` uses ``defaultGenerationParameters``.
    ///     Those set no seed, so the sampler is seeded from fresh entropy and
    ///     the output is not reproducible. Pass parameters with a `seed` for
    ///     reproducible output.
    ///   - cfgScale: Guidance scale for this generation; `nil` uses ``cfgScale``
    ///     as it is when this method is called.
    public func makeGenerator(
        text: String,
        instruction: String? = nil,
        refAudio: MLXArray? = nil,
        refText: String? = nil,
        parameters: GenerateParameters? = nil,
        cfgScale: Float? = nil
    ) throws -> BreezeGenerator {
        try makeGenerator(
            text: text,
            instruction: instruction,
            refAudio: refAudio,
            refText: refText,
            parameters: parameters,
            cfgScale: cfgScale,
            encoders: try promptEncoders()
        )
    }

    /// The public `makeGenerator` with the encoders as an argument, which
    /// tests replace to check the prompt layout without tokenizers.
    func makeGenerator(
        text: String,
        instruction: String?,
        refAudio: MLXArray?,
        refText: String?,
        parameters: GenerateParameters?,
        cfgScale: Float?,
        encoders: BreezePromptEncoders
    ) throws -> BreezeGenerator {
        if refAudio != nil && (refText?.isEmpty != false) {
            throw AudioGenerationError.invalidInput("Breeze voice cloning needs a reference transcript")
        }
        // Reject bad settings before the reference is encoded and prefilled.
        let (parameters, cfgScale) = try resolvedSettings(parameters: parameters, cfgScale: cfgScale)
        // Voice cloning always prefills the reference prefix, then the
        // target, through a prepared prompt: the same code path, and so the
        // same rounding, as a prompt prepared ahead of time. The output is
        // then the same whether or not the caller caches the reference.
        if let refAudio, let refText {
            return try makeGenerator(
                text: text,
                instruction: instruction,
                prepared: try preparePrompt(refAudio: refAudio, refText: refText, encoders: encoders),
                parameters: parameters,
                cfgScale: cfgScale,
                encoders: encoders
            )
        }
        return try makeGenerator(instruction: instruction, parameters: parameters, cfgScale: cfgScale) {
            try self.targetEmbeddings(text: text, instruction: $0, encoders: encoders)
        }
    }

    /// The parameters and guidance scale a generation uses, after checking them.
    private func resolvedSettings(
        parameters: GenerateParameters?,
        cfgScale: Float?
    ) throws -> (GenerateParameters, Float) {
        let parameters = parameters ?? defaultGenerationParameters
        let cfgScale = cfgScale ?? self.cfgScale
        guard cfgScale.isFinite else {
            throw AudioGenerationError.invalidInput("cfgScale must be finite")
        }
        guard (parameters.maxTokens ?? 750) > 0 else {
            throw AudioGenerationError.invalidInput("maxTokens must be positive")
        }
        return (parameters, cfgScale)
    }

    /// Prepares a voice-cloning reference for many generations: encodes the
    /// clip to codec codes and prefills the backbone with the part of the
    /// prompt that every generation with this reference shares.
    ///
    /// Pass the result to
    /// ``makeGenerator(text:instruction:prepared:parameters:cfgScale:)``,
    /// which then prefills only the target text. With the same seed, a
    /// generator made from a prepared prompt produces exactly the codes that
    /// one made from `refAudio` and `refText` produces: that method prepares
    /// the prompt the same way for each call.
    ///
    /// The backbone is always prefilled in two passes, the prefix and then
    /// the target. In bfloat16 that rounds differently from one pass over the
    /// whole prompt, as the Python reference does, so seeded output differs
    /// from the reference's; the two are equally valid samples.
    ///
    /// The instruction is not part of the prepared prompt. The model encodes
    /// it together with the target text, so it is given to each generation.
    ///
    /// A prepared prompt is never changed after it is made, so any number of
    /// generators can be made from it. Each generator copies the prefix into
    /// caches of its own; see ``BreezePreparedPrompt`` for the threading
    /// contract and memory use.
    public func preparePrompt(refAudio: MLXArray, refText: String) throws -> BreezePreparedPrompt {
        try preparePrompt(refAudio: refAudio, refText: refText, encoders: try promptEncoders())
    }

    func preparePrompt(
        refAudio: MLXArray,
        refText: String,
        encoders: BreezePromptEncoders
    ) throws -> BreezePreparedPrompt {
        guard refText.isEmpty == false else {
            throw AudioGenerationError.invalidInput("Breeze voice cloning needs a reference transcript")
        }
        let codes = try encoders.audio(refAudio)
        return preparePrompt(
            prefix: try referencePrefixEmbeddings(codes: codes, refText: refText, encoders: encoders),
            codes: codes
        )
    }

    /// Prefills the backbone with `prefix`, the model-independent part of
    /// ``preparePrompt(refAudio:refText:)``, which tests drive without
    /// tokenizers.
    func preparePrompt(prefix: MLXArray, codes: MLXArray) -> BreezePreparedPrompt {
        let cache = backboneModel.makeCache()
        // Size each layer's buffer to the prefix exactly, so the prepared
        // prompt holds no unused cache capacity.
        for case let layer as KVCacheSimple in cache {
            layer.step = max(prefix.dim(1), 1)
        }
        _ = backboneModel(inputEmbeddings: prefix, cache: cache)
        let layers = cache.map { layer in
            let state = layer.state
            return (keys: state[0], values: state[1])
        }
        eval(codes, layers.flatMap { [$0.keys, $0.values] })
        return BreezePreparedPrompt(
            model: self,
            referenceCodes: codes,
            tokenCount: prefix.dim(1),
            layers: layers
        )
    }

    /// Starts a step-wise generation from a prepared voice-cloning
    /// reference, prefilling only the target text.
    ///
    /// The result is the generator that
    /// ``makeGenerator(text:instruction:refAudio:refText:parameters:cfgScale:)``
    /// makes from the reference `prepared` was made from, and with the same
    /// seed it produces the same codes. The generator copies the prepared
    /// keys and values as it extends them, so `prepared` is unchanged and can
    /// be shared by any number of generators.
    ///
    /// - Parameter prepared: A prompt prepared by this model's
    ///   ``preparePrompt(refAudio:refText:)``.
    public func makeGenerator(
        text: String,
        instruction: String? = nil,
        prepared: BreezePreparedPrompt,
        parameters: GenerateParameters? = nil,
        cfgScale: Float? = nil
    ) throws -> BreezeGenerator {
        try makeGenerator(
            text: text,
            instruction: instruction,
            prepared: prepared,
            parameters: parameters,
            cfgScale: cfgScale,
            encoders: try promptEncoders()
        )
    }

    func makeGenerator(
        text: String,
        instruction: String?,
        prepared: BreezePreparedPrompt,
        parameters: GenerateParameters?,
        cfgScale: Float?,
        encoders: BreezePromptEncoders
    ) throws -> BreezeGenerator {
        try makeGenerator(
            instruction: instruction,
            prepared: prepared,
            parameters: parameters,
            cfgScale: cfgScale
        ) {
            try self.targetEmbeddings(text: text, instruction: $0, encoders: encoders)
        }
    }

    /// The model-independent part of the public `makeGenerator`, which tests
    /// drive without tokenizers. `prompt` embeds the prompt for an
    /// instruction; it is called with `nil` for the unconditional prompt.
    /// With `prepared`, `prompt` embeds only what follows the prepared prefix.
    func makeGenerator(
        instruction: String?,
        prepared: BreezePreparedPrompt? = nil,
        parameters: GenerateParameters?,
        cfgScale: Float?,
        prompt: (String?) throws -> MLXArray
    ) throws -> BreezeGenerator {
        if let prepared, prepared.model !== self {
            throw AudioGenerationError.invalidInput("The prepared prompt was made by another Breeze model")
        }
        let (parameters, cfgScale) = try resolvedSettings(parameters: parameters, cfgScale: cfgScale)
        let conditionalPrompt = try prompt(instruction)
        let unconditionalPrompt = Self.usesGuidance(instruction: instruction, cfgScale: cfgScale)
            ? try prompt(nil)
            : nil
        return BreezeGenerator(
            model: self,
            prepared: prepared,
            conditionalPrompt: conditionalPrompt,
            unconditionalPrompt: unconditionalPrompt,
            parameters: parameters,
            cfgScale: cfgScale
        )
    }

    /// Starts decoding frames as they are generated. See
    /// ``BreezeStreamingDecoder``.
    ///
    /// - Parameter chunkFrames: How many frames to decode together. The first
    ///   samples are available after this many frames (80 ms of audio each);
    ///   larger chunks decode with less overhead per frame. The default of 4
    ///   (320 ms) costs about twice as much GPU time as decoding the whole
    ///   utterance at once, a small fraction of generation; single frames
    ///   cost about four times as much. Must be positive.
    public func makeStreamingDecoder(chunkFrames: Int = 4) throws -> BreezeStreamingDecoder {
        guard let audioTokenizer else {
            throw AudioGenerationError.modelNotInitialized("Breeze audio tokenizer is not loaded")
        }
        guard chunkFrames > 0 else {
            throw AudioGenerationError.invalidInput("chunkFrames must be positive")
        }
        return BreezeStreamingDecoder(
            tokenizer: audioTokenizer,
            numCodebooks: config.numCodebooks,
            chunkFrames: chunkFrames
        )
    }

    private func streamingSamplesPerFrame() throws -> Int {
        guard let audioTokenizer else {
            throw AudioGenerationError.modelNotInitialized("Breeze audio tokenizer is not loaded")
        }
        return audioTokenizer.decodeUpsampleRate
    }

    /// Decodes codec frames, such as ``BreezeGenerator/frames``, to a mono
    /// waveform at ``sampleRate``. No frames give an empty waveform.
    public func decode(frames: [[Int32]]) throws -> MLXArray {
        guard let audioTokenizer else {
            throw AudioGenerationError.modelNotInitialized("Breeze audio tokenizer is not loaded")
        }
        guard !frames.isEmpty else { return MLXArray.zeros([0]) }
        guard frames.allSatisfy({ $0.count == config.numCodebooks }) else {
            throw AudioGenerationError.invalidInput("Each Breeze frame needs \(config.numCodebooks) codes")
        }
        let codes = MLXArray(frames.flatMap { $0 }).reshaped([1, frames.count, config.numCodebooks])
        let decoded = audioTokenizer.decode(codes)
        var waveform = decoded.0.squeezed()
        let validSamples = decoded.1.asArray(Int32.self).first.map(Int.init) ?? waveform.dim(0)
        if validSamples >= 0 && validSamples < waveform.dim(0) {
            waveform = waveform[..<validSamples]
        }
        return waveform
    }

    /// The target segment, `[S0]<ins_bos>instruction<ins_eos>text`, which
    /// always comes last in the backbone input. The text encoder attends in
    /// both directions, so the instruction's embeddings depend on the text and
    /// cannot be computed, or cached, apart from it.
    func targetEmbeddings(
        text: String,
        instruction: String?,
        encoders: BreezePromptEncoders? = nil
    ) throws -> MLXArray {
        let encoders = try encoders ?? promptEncoders()
        return textEmbeddings(ids: try encoders.text(Self.promptText(text: text, instruction: instruction)))
    }

    /// The reference transcript as the prefix gives it to the text encoder.
    static func referencePromptText(_ refText: String) -> String {
        "[S0]\(refText)"
    }

    /// The voice-cloning prefix of the backbone input: the reference
    /// transcript, the reference clip's codec codes, and a codebook
    /// end-of-speech frame. It does not depend on the target text or the
    /// instruction.
    func referencePrefixEmbeddings(
        codes: MLXArray,
        refText: String,
        encoders: BreezePromptEncoders? = nil
    ) throws -> MLXArray {
        let encoders = try encoders ?? promptEncoders()
        return concatenated([
            textEmbeddings(ids: try encoders.text(Self.referencePromptText(refText))),
            backboneModel.embedTokens(codes),
            backboneModel.embedTokens(codebookEOSFrame),
        ], axis: 1)
    }

    /// A frame of codebook end-of-speech tokens, shaped `[1, 1, numCodebooks]`.
    var codebookEOSFrame: MLXArray {
        MLXArray(
            [Int32](repeating: Int32(config.codebookEOSTokenID), count: config.numCodebooks)
        ).reshaped([1, 1, config.numCodebooks])
    }

    func textEmbeddings(ids: [Int]) -> MLXArray {
        textEncoderProjection(textEncoder(MLXArray(ids.map { Int32($0) }).reshaped([1, -1])))
    }

    /// The loaded tokenizers, as prompt encoders.
    func promptEncoders() throws -> BreezePromptEncoders {
        guard let tokenizer else {
            throw AudioGenerationError.modelNotInitialized("Breeze text tokenizer is not loaded")
        }
        guard audioTokenizer != nil else {
            throw AudioGenerationError.modelNotInitialized("Breeze audio tokenizer is not loaded")
        }
        return BreezePromptEncoders(
            text: { tokenizer.encode(text: $0) },
            audio: { try self.encodeReference($0) }
        )
    }

    /// Encodes a reference clip to codec codes, shaped `[1, frames, numCodebooks]`.
    func encodeReference(_ reference: MLXArray) throws -> MLXArray {
        guard let audioTokenizer else {
            throw AudioGenerationError.modelNotInitialized("Breeze audio tokenizer is not loaded")
        }
        let input: MLXArray
        switch reference.ndim {
        case 1: input = reference.reshaped([1, 1, reference.dim(0)])
        case 2: input = reference.expandedDimensions(axis: 1)
        case 3: input = reference
        default:
            throw AudioGenerationError.invalidInput("Reference audio must have one to three dimensions")
        }
        guard input.dim(0) == 1 else {
            throw AudioGenerationError.invalidInput("Breeze accepts one reference clip per request")
        }
        return audioTokenizer.encode(input).transposed(0, 2, 1)
    }

    func maskReservedTokens(_ logits: MLXArray, allowsEOS: Bool) -> MLXArray {
        var result = logits
        if config.codecVocabSize < config.audioVocabSize {
            let count = config.audioVocabSize - config.codecVocabSize
            let ids = MLXArray((config.codecVocabSize..<config.audioVocabSize).map(Int32.init)).reshaped([1, count])
            result = putAlong(
                result,
                ids,
                values: MLXArray.full([1, count], values: MLXArray(-Float.infinity), dtype: result.dtype),
                axis: -1
            )
        }
        let width = allowsEOS ? config.audioVocabSize + 1 : config.audioVocabSize
        return result[0..., ..<width]
    }

    /// Completes one frame with fresh depth caches and a single host readback.
    ///
    /// Each step feeds only the newest token through the depth decoder, and
    /// sampled tokens stay on the GPU until the frame is done.
    func depthTokens(
        first: Int,
        conditionalHidden: MLXArray,
        unconditionalHidden: MLXArray?,
        cfgScale: Float,
        sampler: TopPSampler?
    ) -> [Int32] {
        let conditionalCache = depthDecoder.model.makeCache()
        depthDecoder.startFrame(backboneHiddenState: conditionalHidden, cache: conditionalCache)
        let unconditionalCache = unconditionalHidden.map { hidden in
            let cache = depthDecoder.model.makeCache()
            depthDecoder.startFrame(backboneHiddenState: hidden, cache: cache)
            return cache
        }

        var token = MLXArray([Int32(first)])
        var sampled = [MLXArray]()
        for headIndex in 0..<(config.numCodebooks - 1) {
            var logits = depthDecoder.stepLogits(
                cache: conditionalCache,
                headIndex: headIndex,
                tokenID: token
            )
            if let unconditionalCache {
                let unconditioned = depthDecoder.stepLogits(
                    cache: unconditionalCache,
                    headIndex: headIndex,
                    tokenID: token
                )
                logits = unconditioned + cfgScale * (logits - unconditioned)
            }
            logits = maskReservedTokens(logits, allowsEOS: false)
            let next = sampler?.sample(logits: logits) ?? argMax(logits, axis: -1)
            token = next.asType(.int32).reshaped([1])
            // Start this step on the GPU while the next one is being built.
            asyncEval(token)
            sampled.append(token)
        }
        guard !sampled.isEmpty else { return [Int32(first)] }
        return [Int32(first)] + concatenated(sampled).asArray(Int32.self)
    }

    func sample(_ logits: MLXArray, sampler: TopPSampler?) -> Int {
        let token = sampler?.sample(logits: logits) ?? argMax(logits, axis: -1)
        eval(token)
        return token.item(Int.self)
    }

    /// Applies the sign-aware repetition penalty to every distinct token in
    /// `generatedTokens`: a positive logit is divided by `penalty`, a negative
    /// one multiplied by it.
    ///
    /// Like the Python reference (`Model._apply_repetition_penalty` in
    /// `mlx_audio/tts/models/breeze_tts/breeze_tts.py`), the generator passes
    /// the first-codebook token of every frame generated so far, with no
    /// window, and applies no penalty in the depth decoder. Breeze therefore
    /// ignores `GenerateParameters.repetitionContextSize`, as the reference
    /// ignores `repetition_context_size`.
    func applyRepetitionPenalty(
        _ logits: MLXArray,
        generatedTokens: [Int],
        penalty: Float
    ) -> MLXArray {
        let unique = Array(Set(generatedTokens)).filter { $0 >= 0 && $0 < logits.dim(-1) }
        guard penalty != 1, !unique.isEmpty else { return logits }
        let ids = MLXArray(unique.map(Int32.init)).reshaped([1, -1])
        let selected = takeAlong(logits, ids, axis: -1)
        let penalized = MLX.where(selected .< 0, selected * penalty, selected / penalty)
        return putAlong(logits, ids, values: penalized, axis: -1)
    }

    public static func fromPretrained(
        _ modelRepo: String,
        cache: HubCache = .default
    ) async throws -> BreezeTTSModel {
        guard let repoID = Repo.ID(rawValue: modelRepo) else {
            throw TTSModelError.invalidRepositoryID(modelRepo)
        }
        let modelDir = try await ModelUtils.resolveOrDownloadModel(
            repoID: repoID,
            requiredExtension: "safetensors",
            cache: cache
        )
        return try await fromModelDirectory(modelDir)
    }

    public static func fromModelDirectory(_ modelDir: URL) async throws -> BreezeTTSModel {
        let data = try Data(contentsOf: modelDir.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(BreezeTTSConfig.self, from: data)
        let model = BreezeTTSModel(config: config)
        let weights = try loadSafetensors(in: modelDir)
        let sanitized = sanitize(weights: weights)

        if config.quantization != nil || config.perLayerQuantization != nil {
            quantize(model: model) { path, _ in
                guard sanitized["\(path).scales"] != nil else { return nil }
                if let layer = config.perLayerQuantization?.quantization(layer: path) {
                    return layer.asTuple
                }
                return config.quantization?.asTuple
            }
        }
        try model.update(
            parameters: ModuleParameters.unflattened(sanitized.map { ($0.key, $0.value) }),
            verify: .all
        )
        eval(model.parameters())
        model.tokenizer = try await AutoTokenizer.from(modelFolder: modelDir)
        model.audioTokenizer = try loadAudioTokenizer(
            from: modelDir.appendingPathComponent("audio_tokenizer")
        )
        return model
    }

    private static func loadSafetensors(in directory: URL) throws -> [String: MLXArray] {
        var result = [String: MLXArray]()
        let files = try FileManager.default.contentsOfDirectory(
            at: directory,
            includingPropertiesForKeys: nil
        )
        for file in files where file.pathExtension == "safetensors" {
            result.merge(try MLX.loadArrays(url: file)) { _, new in new }
        }
        return result
    }

    private static func loadAudioTokenizer(from directory: URL) throws -> Qwen3TTSSpeechTokenizer {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory),
              isDirectory.boolValue else {
            throw AudioGenerationError.modelNotInitialized("Breeze checkpoint has no audio_tokenizer directory")
        }
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        let config = try JSONDecoder().decode(Qwen3TTSTokenizerConfig.self, from: data)
        let tokenizer = Qwen3TTSSpeechTokenizer(config: config)
        let weights = try loadSafetensors(in: directory)
        let sanitized = Qwen3TTSSpeechTokenizer.sanitize(weights: weights)
        try tokenizer.update(
            parameters: ModuleParameters.unflattened(sanitized.map { ($0.key, $0.value) }),
            verify: .all
        )
        eval(tokenizer.parameters())
        return tokenizer
    }
}

/// Turns prompt text into token IDs and a reference clip into codec codes,
/// shaped `[1, frames, numCodebooks]`. ``BreezeTTSModel/promptEncoders()``
/// gives the loaded tokenizers; tests substitute their own to check the
/// prompt layout without them.
struct BreezePromptEncoders {
    var text: (String) throws -> [Int]
    var audio: (MLXArray) throws -> MLXArray
}
