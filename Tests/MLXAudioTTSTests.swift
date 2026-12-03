//  Run the TTS suites in this file:
//    xcodebuild test \
//      -scheme MLXAudio-Package \
//      -destination 'platform=macOS' \
//      -parallel-testing-enabled NO \
//      -only-testing:MLXAudioTests/SopranoTextCleaningTests \
//      CODE_SIGNING_ALLOWED=NO
//
//  Run a single category:
//    -only-testing:'MLXAudioTests/SopranoTextCleaningTests'
//
//  Run a single test (note the trailing parentheses for Swift Testing):
//    -only-testing:'MLXAudioTests/SopranoTextCleaningTests/testTextCleaning()'
//
//  Filter test results:
//    2>&1 | grep --color=never -E '(Suite.*started|Test test.*started|passed after|failed after|TEST SUCCEEDED|TEST FAILED|Suite.*passed|Test run)'

import Testing
import MLX
import MLXNN
import Metal
import Tokenizers
import Foundation
import HuggingFace

private let metalAvailable: Bool = {
    #if canImport(Metal)
    return MTLCreateSystemDefaultDevice() != nil
    #else
    return false
    #endif
}()

@testable import MLXAudioCore
@testable import MLXAudioTTS
@testable import MLXAudioCodecs

private func loadTTSNetworkFixture(sampleRate: Int, maxSamples: Int) throws -> MaterializedArray {
    let audioURL = Bundle.module.url(
        forResource: "intention",
        withExtension: "wav",
        subdirectory: "media"
    )!
    let (_, audio) = try loadAudioArray(from: audioURL, sampleRate: sampleRate)
    let sampleCount = min(audio.shape[0], maxSamples)
    return audio[0..<sampleCount].materialized()
}

private func writeTestFile(_ url: URL, contents: String) throws {
    let data = try #require(contents.data(using: .utf8))
    try data.write(to: url)
}

private func makeTemporaryArtifactDirectory(prefix: String) throws -> URL {
    let directory = FileManager.default.temporaryDirectory
        .appendingPathComponent("\(prefix)-\(UUID().uuidString)", isDirectory: true)
    try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
    return directory
}

private func cleanupTemporaryArtifactDirectory(_ directory: URL) {
    try? FileManager.default.removeItem(at: directory)
}

private struct MossFakeTokenizer: MossTextTokenizing {
    func encode(_ text: String) -> [Int] {
        text.utf8.map { Int($0 % 50) + 10 }
    }

    func decode(_ tokenIDs: [Int]) -> String {
        String(tokenIDs.map { Character(UnicodeScalar(($0 - 10) % 50 + 65)!) })
    }
}

private struct MossTTSFullFakeTokenizer: MossTTSTextTokenizing {
    private let tokenIDsByString: [String: Int] = [
        "<|im_start|>": 151_644,
        "<|im_end|>": 151_645,
        "<|audio_start|>": 151_652,
        "<|audio_end|>": 151_653,
        "<|audio_user_slot|>": 151_654,
        "<|audio_assistant_gen_slot|>": 151_656,
        "<|audio_assistant_delay_slot|>": 151_662,
    ]

    private var tokenStringsByID: [Int: String] {
        Dictionary(uniqueKeysWithValues: tokenIDsByString.map { ($0.value, $0.key) })
    }

    private var orderedSpecialTokens: [(String, Int)] {
        tokenIDsByString.sorted { lhs, rhs in
            lhs.key.count == rhs.key.count ? lhs.key < rhs.key : lhs.key.count > rhs.key.count
        }
    }

    func encode(_ text: String) -> [Int] {
        var result: [Int] = []
        var index = text.startIndex
        while index < text.endIndex {
            var matched = false
            let suffix = text[index...]
            for (token, id) in orderedSpecialTokens where suffix.hasPrefix(token) {
                result.append(id)
                index = text.index(index, offsetBy: token.count)
                matched = true
                break
            }
            if !matched {
                let scalar = text[index].unicodeScalars.first?.value ?? 0
                result.append(1_000 + Int(scalar % 500))
                index = text.index(after: index)
            }
        }
        return result
    }

    func decode(_ tokenIDs: [Int]) -> String {
        tokenIDs.map { tokenStringsByID[$0] ?? "<\($0)>" }.joined()
    }

    func tokenString(for tokenID: Int) -> String? {
        tokenStringsByID[tokenID]
    }
}

private func makeTinyMossConfig(nVQ: Int = 2) throws -> MossTTSNanoConfig {
    try MossTTSNanoConfig(
        gpt2Config: MossGPT2Config(
            vocabSize: 128,
            nPositions: 64,
            nCtx: 64,
            nEmbd: 16,
            nLayer: 1,
            nHead: 4,
            nInner: 32,
            positionEmbeddingType: "rope"
        ),
        nVQ: nVQ,
        audioVocabSize: 8,
        audioCodebookSizes: Array(repeating: 8, count: nVQ),
        audioPadTokenID: 8,
        localTransformerLayers: 1,
        maxPositionEmbeddings: 64,
        hiddenSize: 16,
        vocabSize: 128
    )
}

@Suite("MOSS TTS Nano Tests")
struct MossTTSNanoTests {
    @Test func configDecodesUpstreamAliases() throws {
        let json = """
        {
          "model_type": "moss_tts_nano",
          "n_vq": 2,
          "audio_vocab_size": 8,
          "audio_codebook_sizes": [8, 9],
          "gpt2_config": {
            "vocab_size": 128,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "intermediate_size": 32,
            "position_embedding_type": "rope"
          }
        }
        """
        let config = try JSONDecoder().decode(MossTTSNanoConfig.self, from: Data(json.utf8))
        #expect(config.nVQ == 2)
        #expect(config.audioCodebookSizes == [8, 9])
        #expect(config.gpt2Config.nEmbd == 16)
        #expect(config.gpt2Config.nLayer == 1)
        #expect(config.gpt2Config.nHead == 4)
        #expect(config.localGPT2Config().nPositions == 3)
    }

    @Test func configRejectsBadCodebookCount() {
        #expect(throws: DecodingError.self) {
            _ = try MossTTSNanoConfig(nVQ: 2, audioCodebookSizes: [8])
        }
    }

    @Test func textUtilitiesMatchPromptShape() throws {
        let tokenizer = MossFakeTokenizer()
        let config = try makeTinyMossConfig()

        let prefix = mossBuildUserPromptPrefix(tokenizer: tokenizer, config: config)
        #expect(prefix.first == config.imStartTokenID)
        #expect(prefix.count > 5)

        let prepared = try mossPrepareTextForSentenceChunking("hello world")
        #expect(prepared == "        Hello world.")

        let chunks = try mossSplitTextIntoBestSentences(
            tokenizer: tokenizer,
            text: "one two three, four five six, seven eight nine.",
            maxTokens: 14
        )
        #expect(chunks.count > 1)
    }

    @Test func sentencePieceBPEUsesMergeScores() throws {
        let json = """
        {
          "model": {
            "type": "BPE",
            "unk_id": 0,
            "vocab": [
              ["<unk>", 0.0],
              ["▁", -100.0],
              ["A", -100.0],
              ["B", -100.0],
              ["C", -100.0],
              ["▁A", -10.0],
              ["AB", -20.0],
              ["BC", -1.0]
            ]
          }
        }
        """
        let tokenizer = try SentencePieceTokenizer(tokenizerJSONData: Data(json.utf8))
        #expect(tokenizer.encodeWithByteFallback("ABC") == [5, 7])
    }

    @Test func promptRowsAndEmbeddingsHaveExpectedShapes() throws {
        let config = try makeTinyMossConfig()
        let model = MossTTSNanoModel(config: config)

        let textRows = model.buildTextRows([11, 12]).asArray(Int32.self)
        #expect(textRows == [11, 8, 8, 12, 8, 8])

        let promptCodes = MLXArray([Int32(1), Int32(2), Int32(3), Int32(4)], [2, 2])
        let audioRows = try model.buildAudioPrefixRows(
            promptAudioCodes: promptCodes,
            slotTokenID: config.audioUserSlotTokenID
        )
        #expect(audioRows.asArray(Int32.self) == [8, 1, 2, 8, 3, 4])

        let inputIDs = MLXArray([Int32(11), 1, 8, 12, 8, 2], [1, 2, 3]).asType(.int32)
        let embeds = try model.buildInputsEmbeds(inputIDs)
        #expect(embeds.shape == [1, 2, 16])
    }

    @Test func inferenceInputBuilderCombinesTextAndReferenceAudio() throws {
        let tokenizer = MossFakeTokenizer()
        let config = try makeTinyMossConfig()
        let model = MossTTSNanoModel(config: config)
        let promptCodes = MLXArray([Int32(1), Int32(2), Int32(3), Int32(4)], [2, 2])

        let prepared = try model.buildInferenceInputIDs(
            text: "target",
            tokenizer: tokenizer,
            promptAudioCodes: promptCodes
        )

        #expect(prepared.inputIDs.ndim == 3)
        #expect(prepared.inputIDs.dim(0) == 1)
        #expect(prepared.inputIDs.dim(2) == config.nVQ + 1)
        #expect(prepared.attentionMask.shape == [1, prepared.inputIDs.dim(1)])
    }

    @Test func samplingRestrictsAssistantTextCandidates() throws {
        var values = Array(repeating: Float(-10), count: 16)
        values[9] = 3
        values[7] = 1
        let logits = MLXArray(values, [1, 16])

        let next = try mossSampleAssistantTextToken(
            textLogits: logits,
            audioAssistantSlotTokenID: 9,
            audioEndTokenID: 7,
            doSample: false,
            temperature: 1,
            topK: 50,
            topP: 1
        )
        #expect(next.asArray(Int32.self) == [9])
    }

    @Test func samplingAppliesRepetitionPenaltyAndTopK() {
        let logits = MLXArray([Float(0), Float(2), Float(-2), Float(1)], [1, 4])
        let penalized = mossApplyRepetitionPenalty(
            logits: logits,
            previousTokenIDs: MLXArray([Int32(1), Int32(2)]),
            penalty: 2
        ).asArray(Float.self)
        #expect(abs(penalized[1] - 1) < 0.0001)
        #expect(abs(penalized[2] + 4) < 0.0001)

        let topK = mossApplyTopK(logits, topK: 2).asArray(Float.self)
        #expect(topK[0].isInfinite && topK[0] < 0)
        #expect(topK[1] == 2)
        #expect(topK[2].isInfinite && topK[2] < 0)
        #expect(topK[3] == 1)
    }

    @Test func samplingTopPMatchesPythonTailMask() {
        let logits = MLXArray(
            [0.55, 0.25, 0.15, 0.05].map { Float(log($0)) },
            [1, 4]
        )
        let topP = mossApplyTopP(logits, topP: 0.79).asArray(Float.self)
        #expect(topP[0].isFinite)
        #expect(topP[1].isFinite)
        #expect(topP[2].isInfinite && topP[2] < 0)
        #expect(topP[3].isInfinite && topP[3] < 0)
    }

    @Test func defaultSamplingParametersMatchPythonCLIForMoss() throws {
        let model = MossTTSNanoModel(config: try makeTinyMossConfig())
        #expect(model.defaultGenerationParameters.temperature == 0.7)
        #expect(model.defaultGenerationParameters.topP == 0.9)
        #expect(model.defaultGenerationParameters.topK == 50)
        #expect(model.defaultGenerationParameters.repetitionPenalty == 1.1)
    }

    @Test func sanitizeDropsUnusedUpstreamHeads() throws {
        let model = MossTTSNanoModel(config: try makeTinyMossConfig())
        let tensor = MLXArray.zeros([1], dtype: .float32)
        let sanitized = model.sanitize(weights: [
            "text_lm_head.weight": tensor,
            "audio_lm_heads.0.weight": tensor,
            "local_transformer.wte.weight": tensor,
            "transformer.wte.weight": tensor,
        ])

        #expect(sanitized["text_lm_head.weight"] == nil)
        #expect(sanitized["audio_lm_heads.0.weight"] == nil)
        #expect(sanitized["local_transformer.wte.weight"] == nil)
        #expect(sanitized["transformer.wte.weight"] != nil)
    }

    @Test func audioTokenizerConfigAndEmptyDecodePath() throws {
        let directory = try makeTemporaryArtifactDirectory(prefix: "tiny-moss-audio-tokenizer")
        defer { cleanupTemporaryArtifactDirectory(directory) }
        let configJSON = """
        {
          "sample_rate": 48000,
          "sampling_rate": 48000,
          "downsample_rate": 4,
          "number_channels": 2,
          "enable_channel_interleave": true,
          "encoder_kwargs": [
            { "module_type": "PatchedPretransform", "patch_size": 2 }
          ],
          "decoder_kwargs": [
            { "module_type": "PatchedPretransform", "patch_size": 2 }
          ],
          "quantizer_type": "rlfq",
          "quantizer_kwargs": {
            "input_dim": 2,
            "rvq_dim": 2,
            "output_dim": 2,
            "num_quantizers": 1,
            "codebook_size": 4,
            "codebook_dim": 2
          }
        }
        """
        try writeTestFile(directory.appendingPathComponent("config.json"), contents: configJSON)
        let parsed = try MossAudioTokenizerConfig.fromFile(directory.appendingPathComponent("config.json"))
        #expect(parsed.numberChannels == 2)
        #expect(parsed.encoderKwargs.count == 1)

        let tokenizer = try MLXMossAudioTokenizer(config: parsed)
        #expect(tokenizer.numQuantizers == 1)
        let empty = try tokenizer.decodeAudioCodes(MLXArray.zeros([0, 1], type: Int32.self), numQuantizers: 1)
        #expect(empty.shape == [0, 2])
    }

    @Test func ttsModelResolutionIncludesMossNano() {
        #expect(TTS.resolveModelType(modelRepo: "mlx-community/MOSS-TTS-Nano") == "moss_tts_nano")
        #expect(TTS.resolveModelType(modelRepo: "anything", modelType: "moss_tts_nano") == "moss_tts_nano")
    }
}

@Suite("MOSS TTS Full Tests")
struct MossTTSFullTests {
    @Test func configDecodesDelayAndLocalVariants() throws {
        let delayJSON = """
        {
          "model_type": "moss_tts_delay",
          "n_vq": 16,
          "audio_vocab_size": 1024,
          "sampling_rate": 24000,
          "language_config": {
            "vocab_size": 151936,
            "hidden_size": 2048,
            "num_hidden_layers": 2,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "rope_parameters": { "rope_theta": 1000000.0 }
          }
        }
        """
        let delay = try JSONDecoder().decode(MossTTSConfig.self, from: Data(delayJSON.utf8))
        #expect(delay.nVQ == 16)
        #expect(delay.samplingRate == 24_000)
        #expect(delay.languageConfig.ropeTheta == 1_000_000)
        #expect(delay.isLocalTransformer == false)

        let localJSON = """
        {
          "model_type": "moss_tts_delay",
          "n_vq": 32,
          "audio_vocab_size": 1024,
          "sample_rate": 24000,
          "additional_mlp_ffn_hidden_size": 4096,
          "local_ffn_hidden_size": 4096,
          "local_hidden_size": 1536,
          "local_num_layers": 4,
          "language_config": {
            "vocab_size": 151936,
            "hidden_size": 2048,
            "num_hidden_layers": 2,
            "intermediate_size": 6144,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "head_dim": 128
          }
        }
        """
        let local = try JSONDecoder().decode(MossTTSConfig.self, from: Data(localJSON.utf8))
        #expect(local.isLocalTransformer)
        #expect(local.samplingRate == 24_000)
        let localTransformer = try local.localTransformerConfig()
        #expect(localTransformer.hiddenSize == 1536)
        #expect(localTransformer.intermediateSize == 4096)
        #expect(localTransformer.numHiddenLayers == 4)
    }

    @Test func audioTokenizerMissingChannelCountDefaultsToMono() throws {
        let directory = try makeTemporaryArtifactDirectory(prefix: "full-moss-audio-tokenizer")
        defer { cleanupTemporaryArtifactDirectory(directory) }
        let configJSON = """
        {
          "sample_rate": 24000,
          "sampling_rate": 24000,
          "downsample_rate": 1920,
          "enable_channel_interleave": true,
          "quantizer_type": "rlfq",
          "quantizer_kwargs": {
            "num_quantizers": 32,
            "codebook_size": 1024,
            "codebook_dim": 8
          }
        }
        """
        try writeTestFile(directory.appendingPathComponent("config.json"), contents: configJSON)
        let parsed = try MossAudioTokenizerConfig.fromFile(directory.appendingPathComponent("config.json"))
        #expect(parsed.numberChannels == 1)
        #expect(parsed.downsampleRate == 1_920)
    }

    @Test func delayPatternRoundTripsAudioCodes() throws {
        let codes = MLXArray([Int32(1), 2, 3, 4, 5, 6], [2, 3]).asType(.int32)
        let delayed = try mossTTSApplyDelayPattern(codes, padCode: 99)
        #expect(delayed.asArray(Int32.self) == [
            1, 99, 99,
            4, 2, 99,
            99, 5, 3,
            99, 99, 6,
        ])
        let restored = try mossTTSApplyDeDelayPattern(delayed)
        #expect(restored.asArray(Int32.self) == codes.asArray(Int32.self))
    }

    @Test func delayProcessorBuildsReferencePromptRows() throws {
        let config = MossTTSConfig(nVQ: 3, audioPadCode: 99)
        let tokenizer = MossTTSFullFakeTokenizer()
        let processor = try MossTTSDelayProcessor(tokenizer: tokenizer, config: config)
        let reference = MLXArray([Int32(1), 2, 3, 4, 5, 6], [2, 3]).asType(.int32)
        let user = processor.buildUserMessage(text: "target", reference: [reference], language: "English")

        let batch = try processor([[user]], mode: "generation")
        #expect(batch.inputIDs.dim(0) == 1)
        #expect(batch.inputIDs.dim(2) == 4)

        let textColumn = batch.inputIDs[0, 0..., 0].asArray(Int32.self).map(Int.init)
        #expect(textColumn.contains(config.audioStartTokenID))
        #expect(textColumn.contains(config.audioEndTokenID))
        #expect(textColumn.contains(config.audioUserSlotTokenID))

        let audioColumns = batch.inputIDs[0, 0..., 1...].asArray(Int32.self)
        #expect(audioColumns.contains(1))
        #expect(audioColumns.contains(6))
    }

    @Test func standardPromptOmitsSceneField() throws {
        let config = MossTTSConfig(nVQ: 32)
        let processor = try MossTTSDelayProcessor(tokenizer: MossTTSFullFakeTokenizer(), config: config)
        let user = processor.buildUserMessage(text: "target", language: "English", scene: "studio")

        #expect(!user.content.contains("- Scene:"))
        #expect(user.content.contains("- Text:\ntarget"))
    }

    @Test func dialoguePromptKeepsSceneField() throws {
        let config = MossTTSConfig(nVQ: 16)
        let processor = try MossTTSDelayProcessor(tokenizer: MossTTSFullFakeTokenizer(), config: config)
        let user = processor.buildUserMessage(text: "target", language: "English", scene: "studio")

        #expect(user.content.contains("- Scene:\nstudio"))
        #expect(user.content.contains("- Text:\ntarget"))
    }

    @Test func localProcessorAppendsAudioStartWithoutDelayPattern() throws {
        let language = MossQwen3Config(
            vocabSize: 151_936,
            hiddenSize: 64,
            numHiddenLayers: 1,
            intermediateSize: 128,
            numAttentionHeads: 4,
            numKeyValueHeads: 4,
            headDim: 16
        )
        let config = MossTTSConfig(
            languageConfig: language,
            nVQ: 3,
            audioPadCode: 99,
            additionalMLPFFNHiddenSize: 128,
            localFFNHiddenSize: 128,
            localHiddenSize: 64,
            localNumLayers: 1
        )
        let processor = try MossTTSLocalProcessor(tokenizer: MossTTSFullFakeTokenizer(), config: config)
        let user = processor.buildUserMessage(text: "target", language: "English")

        let batch = try processor([[user]], mode: "generation")
        let textColumn = batch.inputIDs[0, 0..., 0].asArray(Int32.self).map(Int.init)
        #expect(textColumn.last == config.audioStartTokenID)
        #expect(batch.inputIDs[0, -1, 1...].asArray(Int32.self).allSatisfy { $0 == Int32(config.audioPadCode) })
    }

    @Test func ttsModelResolutionIncludesFullMossVariants() {
        #expect(TTS.resolveModelType(modelRepo: "OpenMOSS-Team/MOSS-TTS") == "moss_tts_delay")
        #expect(TTS.resolveModelType(modelRepo: "OpenMOSS-Team/MOSS-TTSD-v1.0") == "moss_tts_delay")
        #expect(TTS.resolveModelType(modelRepo: "OpenMOSS-Team/MOSS-TTS-Local-Transformer") == "moss_tts_local")
        #expect(TTS.resolveModelType(modelRepo: "anything", modelType: "moss_tts_delay") == "moss_tts_delay")
    }
}

private func makeTinyQwenTokenizerDirectory() throws -> URL {
    let directory = try makeTemporaryArtifactDirectory(prefix: "tiny-qwen3-tokenizer")

    let tokenizerConfig = """
    {
      "tokenizer_class": "GPT2Tokenizer",
      "bos_token": "<bos>",
      "eos_token": "<eos>",
      "unk_token": "<unk>",
      "pad_token": "<pad>",
      "model_max_length": 128,
      "do_lower_case": false
    }
    """

    let tokenizerData = """
    {
      "version": "1.0",
      "truncation": null,
      "padding": null,
      "added_tokens": [
        { "id": 0, "content": "<bos>", "special": true },
        { "id": 1, "content": "<pad>", "special": true },
        { "id": 2, "content": "<eos>", "special": true },
        { "id": 3, "content": "<unk>", "special": true },
        { "id": 4, "content": "<|im_start|>", "special": true },
        { "id": 5, "content": "<|im_end|>", "special": true },
        { "id": 6, "content": "assistant", "special": false },
        { "id": 7, "content": "user", "special": false },
        { "id": 8, "content": "one", "special": false },
        { "id": 9, "content": "two", "special": false },
        { "id": 10, "content": "three", "special": false },
        { "id": 18, "content": "\\n", "special": false }
      ],
      "model": {
        "type": "BPE",
        "vocab": {
          "<bos>": 0,
          "<pad>": 1,
          "<eos>": 2,
          "<unk>": 3,
          "<|im_start|>": 4,
          "<|im_end|>": 5,
          "assistant": 6,
          "user": 7,
          "one": 8,
          "two": 9,
          "three": 10,
          "four": 11,
          "five": 12,
          "target": 13,
          "voice": 14,
          "prompt": 15,
          "sample": 16,
          "english": 17,
          "\\n": 18
        },
        "merges": [],
        "continuing_subword_prefix": "",
        "end_of_word_suffix": "",
        "unk_token": "<unk>"
      },
      "normalizer": {
        "type": "Lowercase"
      },
      "pre_tokenizer": {
        "type": "Whitespace"
      }
    }
    """

    try writeTestFile(directory.appendingPathComponent("tokenizer_config.json"), contents: tokenizerConfig)
    try writeTestFile(directory.appendingPathComponent("tokenizer.json"), contents: tokenizerData)
    return directory
}

private func makeTinyQwen3TTSModel(
    ttsModelType: String,
    includeSpeechEncoder: Bool,
    speakerIDEntries: String = "",
    dialectEntries: String = "",
    speakerEncoderConfig: String = ""
) async throws -> (model: Qwen3TTSModel, tokenizerDirectory: URL) {
    let tokenizerDirectory = try makeTinyQwenTokenizerDirectory()
    let speakerEncoderJSON = speakerEncoderConfig.isEmpty ? "" : #""speaker_encoder_config": "# + speakerEncoderConfig + ","
    let encoderConfigJSON = includeSpeechEncoder ? #""encoder_config": {},"# : ""
    let spkIdJSON = speakerIDEntries.isEmpty ? "" : #""spk_id": {"# + speakerIDEntries + "},"
    let spkDialectJSON = dialectEntries.isEmpty ? "" : #""spk_is_dialect": {"# + dialectEntries + "},"
    let configJSON = """
    {
      "model_type": "qwen3_tts",
      "tts_model_type": "\(ttsModelType)",
      "tts_model_size": "tiny",
      "tokenizer_type": "qwen3_tts_tokenizer_12hz",
      "im_start_token_id": 4,
      "im_end_token_id": 5,
      "tts_pad_token_id": 21,
      "tts_bos_token_id": 22,
      "tts_eos_token_id": 23,
      "sample_rate": 24000,
      \(speakerEncoderJSON)
      "talker_config": {
        "vocab_size": 3072,
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 4,
        "max_position_embeddings": 128,
        "num_code_groups": 2,
        "text_hidden_size": 16,
        "text_vocab_size": 64,
        "codec_eos_token_id": 3050,
        "codec_think_id": 3051,
        "codec_nothink_id": 3052,
        "codec_think_bos_id": 3053,
        "codec_think_eos_id": 3054,
        "codec_pad_id": 3055,
        "codec_bos_id": 3056,
        "codec_language_id": {
          "english": 3057
        },
        \(spkIdJSON)
        \(spkDialectJSON)
        "code_predictor_config": {
          "vocab_size": 2048,
          "hidden_size": 16,
          "intermediate_size": 32,
          "num_hidden_layers": 1,
          "num_attention_heads": 4,
          "num_key_value_heads": 4,
          "head_dim": 4,
          "max_position_embeddings": 128,
          "num_code_groups": 2
        }
      },
      "tokenizer_config": {
        "encoder_valid_num_quantizers": 2,
        \(encoderConfigJSON)
        "decoder_config": { "num_quantizers": 2 }
      }
    }
    """

    let configData = Data(configJSON.utf8)
    let config = try JSONDecoder().decode(Qwen3TTSModelConfig.self, from: configData)
    let model = Qwen3TTSModel(config: config)
    model.tokenizer = try await AutoTokenizer.from(modelFolder: tokenizerDirectory)
    model.speechTokenizer = Qwen3TTSSpeechTokenizer(config: try #require(config.tokenizerConfig))
    return (model, tokenizerDirectory)
}

private func collectQwen3TTSStream(
    _ stream: AsyncThrowingStream<AudioGeneration, Error>
) async throws -> sending (tokenCount: Int, infoCount: Int, lastAudio: MLXArray?) {
    var tokenCount = 0
    var infoCount = 0
    var lastAudio: MLXArray?

    for try await event in stream {
        switch event {
        case .token:
            tokenCount += 1
        case .info:
            infoCount += 1
        case .audio(let audio):
            lastAudio = audio
        case .progress:
            break
        }
    }

    return (tokenCount, infoCount, lastAudio)
}

private struct FakeFishTokenizer: FishSpeechTokenizing {
    let vocabSize = 8_192
    let eosTokenID = 99
    let padTokenID = 0
    let semanticBeginID = 1_000
    let semanticEndID = 5_095

    func encode(_ text: String, addSpecialTokens: Bool) -> [Int] {
        switch text {
        case "\(fishSpeechIMStartToken)\(FishSpeechRole.assistant.rawValue)\n\(fishSpeechVoiceModalityToken)":
            return [11]
        case "\(fishSpeechIMEndToken)\n":
            return [12]
        case "hi":
            return [13, 14]
        default:
            return text.utf8.map(Int.init)
        }
    }

    func decode(_ tokens: [Int], skipSpecialTokens: Bool) -> String {
        tokens.map(String.init).joined(separator: ",")
    }

    func tokenID(for token: String) -> Int? {
        switch token {
        case fishSpeechEOSToken:
            return eosTokenID
        case fishSpeechPadToken:
            return padTokenID
        case fishSpeechIMEndToken:
            return 12
        default:
            return nil
        }
    }
}

private func makeTinyFishSpeechConfig() -> FishSpeechConfig {
    FishSpeechConfig(
        textConfig: FishTextConfig(
            vocabSize: 128,
            nLayer: 1,
            nHead: 2,
            dim: 8,
            intermediateSize: 16,
            nLocalHeads: 2,
            headDim: 4,
            maxSeqLen: 64
        ),
        audioDecoderConfig: FishAudioDecoderConfig(
            vocabSize: 32,
            nLayer: 1,
            nHead: 2,
            dim: 8,
            intermediateSize: 16,
            nLocalHeads: 2,
            headDim: 4,
            maxSeqLen: 8,
            textDim: 8,
            numCodebooks: 2
        )
    )
}

private func makeTinyEchoTTSConfig(numSteps: Int = 1, sequenceLength: Int = 4) -> EchoTTSConfig {
    EchoTTSConfig(
        dit: EchoDiTConfig(
            latentSize: 8,
            modelSize: 32,
            numLayers: 2,
            numHeads: 4,
            intermediateSize: 64,
            normEps: 1e-5,
            textVocabSize: 256,
            textModelSize: 32,
            textNumLayers: 1,
            textNumHeads: 4,
            textIntermediateSize: 64,
            speakerPatchSize: 2,
            speakerModelSize: 32,
            speakerNumLayers: 1,
            speakerNumHeads: 4,
            speakerIntermediateSize: 64,
            timestepEmbedSize: 16,
            adalnRank: 8
        ),
        sampler: EchoTTSSamplerConfig(
            numSteps: numSteps,
            cfgScaleText: 1,
            cfgScaleSpeaker: 1,
            sequenceLength: sequenceLength
        )
    )
}

private final class StreamCancellationState: @unchecked Sendable {
    private let lock = NSLock()
    private var producerCancelled = false

    func markCancelled() {
        lock.lock()
        producerCancelled = true
        lock.unlock()
    }

    var wasCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return producerCancelled
    }
}

private final class ProxyCancellationProbeModel: SpeechGenerationModel, @unchecked Sendable {
    let sampleRate = 24_000
    let defaultGenerationParameters = GenerateParameters(maxTokens: 1)

    private let state: StreamCancellationState

    init(state: StreamCancellationState) {
        self.state = state
    }

    func generate(
        text: String,
        voice: String?,
        refAudio: MaterializedArray?,
        refText: String?,
        language: String?,
        generationParameters: GenerateParameters
    ) async throws -> MaterializedArray {
        MLXArray.zeros([0], dtype: .float32).materialized()
    }

    func generateStream(
        text: String,
        voice: String?,
        refAudio: MaterializedArray?,
        refText: String?,
        language: String?,
        generationParameters: GenerateParameters
    ) -> AsyncThrowingStream<AudioGeneration, Error> {
        let (stream, continuation) = AsyncThrowingStream<AudioGeneration, Error>.makeStream()
        let task = Task {
            do {
                while true {
                    try Task.checkCancellation()
                    continuation.yield(.audio(MLXArray.zeros([8], dtype: .float32)))
                    try await Task.sleep(nanoseconds: 20_000_000)
                }
            } catch is CancellationError {
                continuation.finish(throwing: CancellationError())
            } catch {
                continuation.finish(throwing: error)
            }
        }
        continuation.onTermination = { @Sendable _ in
            self.state.markCancelled()
            task.cancel()
        }
        return stream
    }

    func generateStream(
        text: String,
        voice: String?,
        refAudio: MaterializedArray?,
        refText: String?,
        language: String?,
        generationParameters: GenerateParameters,
        streamingInterval: Double
    ) -> AsyncThrowingStream<AudioGeneration, Error> {
        generateStream(
            text: text,
            voice: voice,
            refAudio: refAudio,
            refText: refText,
            language: language,
            generationParameters: generationParameters
        )
    }
}

private final class CountingFishAE: EchoTTSAudioCodec, @unchecked Sendable {
    private let lock = NSLock()
    private var _decodeCount = 0

    var decodeCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return _decodeCount
    }

    func encodeZQ(_ audioData: MLXArray) -> MLXArray {
        MLXArray.zeros([audioData.shape[0], 8, max(audioData.shape[2] / 2_048, 1)], dtype: .float32)
    }

    func decodeZQ(_ zQ: MLXArray) -> MLXArray {
        lock.lock()
        _decodeCount += 1
        lock.unlock()
        return MLXArray.zeros([zQ.shape[0], 1, zQ.shape[2] * 2_048], dtype: .float32)
    }
}


// MARK: - Text Cleaning Unit Tests

@Suite("Qwen3TTS")
struct Qwen3TTSTests {

    @Test(arguments: ["custom_voice", "voice_design"])
    func generationPrefillsAllTextBeforeAudio(modelType: String) async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: modelType,
            includeSpeechEncoder: false,
            speakerIDEntries: #""ryan": 100"#,
            dialectEntries: #""ryan": false"#
        )
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }
        let model = fixture.model
        let tokenizer = try #require(model.tokenizer)
        // Project the reference token table in a batch, as the production path
        // does, to avoid Metal GEMM/GEMV rounding differences for single tokens.
        let textEmbeddings = model.talker.textProjection(model.talker.getTextEmbeddings()(
            MLXArray(0 ..< 64).reshaped(1, -1)))
        let speaker: String? = modelType == "custom_voice" ? "ryan" : nil
        let longTextIDs = Array(repeating: [8, 9, 10], count: 20).flatMap { $0 }
        let cases: [(text: String, ids: [Int], language: String, instruct: String?)] = [
            ("one", [8], "auto", nil),
            (Array(repeating: "one two three", count: 20).joined(separator: " "),
             longTextIDs, "English", "one two")
        ]

        for testCase in cases {
            // Keep the fixture faithful to Qwen's three-token role and five-token suffix.
            let chatText = "<|im_start|>assistant\n\(testCase.text)<|im_end|>\n<|im_start|>assistant\n"
            try #require(tokenizer.encode(text: chatText) == [4, 6, 18] + testCase.ids + [5, 18, 4, 6, 18])

            let (prefill, trailingText, textPad) = model.prepareGenerationInputs(
                text: testCase.text,
                language: testCase.language,
                instruct: testCase.instruct,
                speaker: speaker
            )

            // Describe the reference layout as text/codec token pairs, independently
            // of the production slicing, concatenation, and broadcasting operations.
            var tokenPairs: [(text: Int, codec: Int?)] = []
            if testCase.instruct != nil {
                tokenPairs += [4, 7, 18, 8, 9, 5, 18].map { ($0, nil) }
            }
            tokenPairs += [4, 6, 18].map { ($0, nil) }
            var codecPrefix = testCase.language == "auto"
                ? [3052, 3053, 3054]
                : [3051, 3053, 3057, 3054]
            if speaker != nil {
                codecPrefix.append(100)
            }
            tokenPairs += codecPrefix.map { (21, $0) } // tts_pad + codec prefix
            tokenPairs.append((22, 3055)) // tts_bos + codec_pad
            tokenPairs += (testCase.ids + [23]).map { ($0, 3055) } // text/EOS + codec_pad
            tokenPairs.append((21, 3056)) // tts_pad + codec_bos

            func textEmbedding(_ token: Int) -> MLXArray {
                textEmbeddings[0..., token ..< (token + 1), 0...]
            }
            let expectedFrames = tokenPairs.map { pair in
                let text = textEmbedding(pair.text)
                guard let codec = pair.codec else { return text }
                return text + model.talker.getInputEmbeddings()(
                    MLXArray([Int32(codec)]).reshaped(1, 1))
            }
            let expectedPrefill = concatenated(expectedFrames, axis: 1)
            let expectedPad = textEmbedding(21)

            try #require(prefill.shape == [1, tokenPairs.count, 16])
            #expect(allClose(prefill, expectedPrefill, atol: 1e-5).item(Bool.self))
            try #require(trailingText.shape == [1, 1, 16])
            #expect(allClose(trailingText, expectedPad, atol: 1e-5).item(Bool.self))
            #expect(allClose(textPad, expectedPad, atol: 1e-5).item(Bool.self))
        }
    }

    @Test func baseModelUsesReferenceAudioSpeakerEmbeddingWithoutTranscript() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "base",
            includeSpeechEncoder: false,
            speakerEncoderConfig: """
            {"enc_dim": 16, "enc_channels": [16, 16, 16, 16, 48], "enc_attention_channels": 8,
             "enc_res2net_scale": 2, "enc_se_channels": 8}
            """
        )
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }
        let model = fixture.model
        let refAudio = MLXArray((0 ..< 6000).map { i in 0.5 * sin(2 * Float.pi * 440.0 * Float(i) / 24000.0) })
        let textEmbeddings = model.talker.textProjection(model.talker.getTextEmbeddings()(
            MLXArray(0 ..< 64).reshaped(1, -1)))

        let (plain, _, _) = model.prepareGenerationInputs(text: "one", language: "auto", instruct: nil)
        let (prefill, _, _) = model.prepareGenerationInputs(
            text: "one", language: "auto", instruct: nil, refAudio: refAudio)
        let embedding = try #require(model.extractSpeakerEmbedding(refAudio))

        try #require(prefill.shape == [1, plain.dim(1) + 1, 16])
        let expectedSlot = textEmbeddings[0..., 21 ..< 22, 0...] + embedding.reshaped(1, 1, -1)
        #expect(allClose(prefill[0..., 6 ..< 7, 0...], expectedSlot, atol: 1e-5).item(Bool.self))
        #expect(allClose(prefill[0..., 7..., 0...], plain[0..., 6..., 0...], atol: 1e-5).item(Bool.self))
    }

    @Test func speakerEncoderMelMatchesReference() {
        let samples: [Float] = (0 ..< 6000).map { i in
            let phase = 2 * Double.pi * Double(i) / 24000.0
            let value: Double = 0.5 * sin(440.0 * phase) + 0.25 * sin(3000.0 * phase)
            return Float(value)
        }
        let signal = MLXArray(samples)
        let mel = speakerEncoderMelSpectrogram(signal, sampleRate: 24000)
        #expect(mel.shape == [23, 128])

        let reference: [Int: [Float]] = [
            0: [-1.092172, 1.015472, -3.563627, 0.260005],
            11: [-9.130633, 1.482101, -11.512925, 0.213109],
            22: [-1.559293, 1.320042, -4.581027, 0.291832],
        ]
        let values = mel.asArray(Float.self)
        for (frame, expected) in reference {
            for (bin, value) in zip([0, 16, 64, 77], expected) {
                let actual = values[frame * 128 + bin]
                #expect(abs(actual - value) < 2e-3, "frame \(frame) bin \(bin): \(actual)")
            }
        }
    }

    @Test func interleavedMropeHandlesTransposedFrequencies() {
        // Run with TEST_RUNNER_MTL_DEBUG_LAYER=1 to catch the scalar-gather regression.
        let rotary = TalkerRotaryEmbedding(dim: 12, mropeSection: [2, 2, 2])
        // Match the noncontiguous layout produced by the rotary frequency matmul.
        let frequencies = MLXArray(0..<72).reshaped(3, 1, 6, 4).swappedAxes(2, 3)
        let combined = rotary.applyInterleavedMrope(frequencies, mropeSection: [2, 2, 2])
        eval(combined)

        let expected = (0..<4).flatMap { position in
            (0..<6).map { frequency in
                (frequency % 3) * 24 + frequency * 4 + position
            }
        }
        #expect(combined.shape == [1, 4, 6])
        #expect(combined.asArray(Int32.self) == expected.map(Int32.init))
    }

    @Test func streamingDecoderOutputSurvivesFurtherStepsAndReset() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design", includeSpeechEncoder: false)
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }
        let decoder = try #require(fixture.model.speechTokenizer).decoder
        let codes = MLXArray.zeros([1, 2, 1], dtype: .int32)

        let first = decoder.streamingStep(codes)
        let originalSamples = first.asArray(Float.self)
        #expect(!originalSamples.isEmpty)
        #expect(originalSamples.allSatisfy { $0.isFinite })
        let next = decoder.streamingStep(codes)
        decoder.resetStreamingState()

        #expect(ObjectIdentifier(first) != ObjectIdentifier(next))
        #expect(first.asArray(Float.self) == originalSamples)
    }

    @Test func streamingDecodeMatchesFullDecodeAcrossChunks() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design", includeSpeechEncoder: false)
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }
        let decoder = try #require(fixture.model.speechTokenizer).decoder
        let biases = decoder.parameters().flattened()
            .filter { $0.0.hasSuffix(".bias") }
            .map { ($0.0, MLXArray.ones($0.1.shape) * 0.01) }
        decoder.update(parameters: ModuleParameters.unflattened(biases))
        let codes = MLXRandom.randInt(low: 0, high: 16, [1, 2, 6], key: MLXRandom.key(0)).asType(.int32)

        let full = decoder(codes)
        decoder.resetStreamingState()
        let streamed = concatenated(
            stride(from: 0, to: 6, by: 2).map { decoder.streamingStep(codes[0..., 0..., $0 ..< ($0 + 2)]) },
            axis: -1)
        decoder.resetStreamingState()

        #expect(streamed.shape == full.shape)
        #expect(abs(full).max().item(Float.self) < 1)
        #expect(abs(streamed - full).max().item(Float.self) < 1e-4)
    }

    @Test func primedStreamingDecodeMatchesDecodingAfterTheReferenceTail() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design", includeSpeechEncoder: false)
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }
        let decoder = try #require(fixture.model.speechTokenizer).decoder
        let biases = decoder.parameters().flattened()
            .filter { $0.0.hasSuffix(".bias") }
            .map { ($0.0, MLXArray.ones($0.1.shape) * 0.01) }
        decoder.update(parameters: ModuleParameters.unflattened(biases))
        let reference = MLXRandom.randInt(low: 0, high: 16, [1, 2, 30], key: MLXRandom.key(1)).asType(.int32)
        let generated = MLXRandom.randInt(low: 0, high: 16, [1, 2, 6], key: MLXRandom.key(2)).asType(.int32)

        // Non-streaming ICL decodes the reference and the generated codes together, then trims the reference.
        let tail = reference[0..., 0..., 5...]
        let joint = decoder(concatenated([tail, generated], axis: -1))
        let samplesPerCode = joint.dim(-1) / 31
        let expected = joint[0..., 0..., (25 * samplesPerCode)...]

        decoder.resetStreamingState()
        let unprimed = concatenated(
            stride(from: 0, to: 6, by: 2).map { decoder.streamingStep(generated[0..., 0..., $0 ..< ($0 + 2)]) },
            axis: -1)
        decoder.resetStreamingState()
        decoder.primeStreamingState(referenceCodes: reference)
        let primed = concatenated(
            stride(from: 0, to: 6, by: 2).map { decoder.streamingStep(generated[0..., 0..., $0 ..< ($0 + 2)]) },
            axis: -1)
        decoder.resetStreamingState()

        #expect(primed.shape == expected.shape)
        #expect(abs(primed - expected).max().item(Float.self) < 1e-4)
        #expect(abs(unprimed - expected).max().item(Float.self) > 1e-3)
    }

    @Test func decodeKeepsFramesWhoseFirstCodebookIdIsZero() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design", includeSpeechEncoder: false)
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }
        let speechTokenizer = try #require(fixture.model.speechTokenizer)
        for dtype in [DType.int32, .uint32] {
            let codes = MLXArray([3, 1, 0, 5, 7, 2, 0, 0, 2, 4] as [Int32])
                .asType(dtype).reshaped(1, 5, 2)

            let (_, lengths) = speechTokenizer.decode(codes)

            #expect(lengths.asArray(Int32.self) == [Int32(5 * speechTokenizer.decodeUpsampleRate)])
        }
    }

    @Test func decodeExcludesNegativeRightPaddingAndDecodesItAsZero() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design", includeSpeechEncoder: false)
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }
        let speechTokenizer = try #require(fixture.model.speechTokenizer)
        let codebooks = speechTokenizer.decoder.parameters().flattened()
            .filter { $0.0.hasSuffix("embedding_sum") }
            .map { ($0.0, MLXRandom.normal($0.1.shape, key: MLXRandom.key(0))) }
        speechTokenizer.decoder.update(parameters: ModuleParameters.unflattened(codebooks))
        let padded = MLXArray([3, 1, 0, 2, -1, -1, -1, -1] as [Int32]).reshaped(1, 4, 2)
        let zeroPadded = MLXArray([3, 1, 0, 2, 0, 0, 0, 0] as [Int32]).reshaped(1, 4, 2)

        let (wav, lengths) = speechTokenizer.decode(padded)
        let (zeroWav, _) = speechTokenizer.decode(zeroPadded)

        #expect(lengths.asArray(Int32.self) == [Int32(2 * speechTokenizer.decodeUpsampleRate)])
        #expect(wav.shape == zeroWav.shape)
        #expect(abs(wav - zeroWav).max().item(Float.self) == 0)
    }

    @Test func decodeChunkKeepsFramesWhoseFirstCodebookIdIsZero() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design", includeSpeechEncoder: false)
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }
        let speechTokenizer = try #require(fixture.model.speechTokenizer)
        for dtype in [DType.int32, .uint32] {
            let codes = MLXArray([3, 1, 0, 5, 7, 2, 0, 0] as [Int32])
                .asType(dtype).reshaped(1, 4, 2)

            let audio = fixture.model.decodeChunk(codes)

            #expect(audio.dim(0) == 4 * speechTokenizer.decodeUpsampleRate)
        }
    }

    @Test func decoderTransformerAttendsWithinSlidingWindow() throws {
        MLXRandom.seed(0)
        let json = """
            {"latent_dim": 8, "hidden_size": 16, "intermediate_size": 32, "head_dim": 4,
             "num_attention_heads": 4, "num_key_value_heads": 4, "num_hidden_layers": 2,
             "layer_scale_initial_scale": 1.0, "sliding_window": 16}
            """
        let config = try JSONDecoder().decode(Qwen3TTSTokenizerDecoderConfig.self, from: Data(json.utf8))
        let transformer = DecoderTransformer(config: config)
        let x = MLXRandom.normal([1, 100, 8], key: MLXRandom.key(0))

        let query = MLXArray(Int32(0) ..< 100).reshaped(-1, 1)
        let key = MLXArray(Int32(0) ..< 100).reshaped(1, -1)
        let allowed = (key .<= query) .&& (key .> query - 16)
        let reference = transformer(x, mask: which(allowed, Float(0), -Float.infinity))

        let cache = transformer.makeCache()
        var chunks = [MLXArray]()
        var start = 0
        for size in [25, 1, 1, 10, 25, 1, 30, 7] {
            chunks.append(transformer(x[0..., start ..< (start + size)], cache: cache))
            start += size
        }

        #expect(abs(transformer(x) - reference).max().item(Float.self) < 1e-5)
        // Chunked matmuls can use different TF32 kernels on M5 and later,
        // so allow their rounding differences from full-sequence execution.
        #expect(abs(concatenated(chunks, axis: 1) - reference).max().item(Float.self) < 5e-3)
    }

    @Test func speechEncoderTransformerUsesRotateHalfRoPE() throws {
        let json = """
            {"hidden_size": 16, "num_attention_heads": 2, "num_key_value_heads": 2, "num_hidden_layers": 1,
             "intermediate_size": 32, "num_filters": 4, "codebook_dim": 8, "codebook_size": 16,
             "num_quantizers": 2, "rope_theta": 10000}
            """
        let config = try JSONDecoder().decode(Qwen3TTSTokenizerEncoderConfig.self, from: Data(json.utf8))
        let encoder = Qwen3TTSSpeechTokenizerEncoder(config: config, validNumQuantizers: 2)
        let rope = try #require(encoder.encoderTransformer.transformer.layers[0].self_attn.rope)
        let x = MLXRandom.normal([1, 2, 12, 8], key: MLXRandom.key(0))

        // The checkpoint's q/k projections are in Hugging Face layout, which pairs dimension i
        // with i + headDim / 2 (MLX traditional: false), not with i + 1.
        let rotateHalf = RoPE(dimensions: 8, traditional: false, base: 10_000)(x)
        #expect(abs(rope(x) - rotateHalf).max().item(Float.self) < 1e-5)
    }

    @Test func customVoicePromptSplitsSpeakerAndInstruction() {
        let combined = Qwen3TTSModel.parseCustomVoicePrompt("Vivian, very happy and excited.")
        #expect(combined?.speaker == "Vivian")
        #expect(combined?.instruction == "very happy and excited.")

        let speakerOnly = Qwen3TTSModel.parseCustomVoicePrompt(" Vivian ")
        #expect(speakerOnly?.speaker == "Vivian")
        #expect(speakerOnly?.instruction == nil)

        #expect(Qwen3TTSModel.parseCustomVoicePrompt(nil)?.speaker == nil)
        #expect(Qwen3TTSModel.parseCustomVoicePrompt("   ")?.speaker == nil)
    }

    @Test func prepareReferenceConditioningBuildsReusableReferenceState() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design",
            includeSpeechEncoder: true
        )
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }

        let refAudio = try loadTTSNetworkFixture(sampleRate: 24_000, maxSamples: 24_000)
        let conditioning = try fixture.model.prepareReferenceConditioning(
            refAudio: refAudio,
            refText: "one two three four five one two three four five",
            language: "English"
        )

        #expect(conditioning.speakerEmbedding == nil)
        #expect(conditioning.referenceSpeechCodes.ndim == 3)
        #expect(conditioning.referenceSpeechCodes.dim(0) == 1)
        #expect(conditioning.referenceSpeechCodes.dim(1) == 2)
        #expect(conditioning.referenceSpeechCodes.dim(2) > 0)
        #expect(conditioning.referenceTextTokenIDs.ndim == 2)
        #expect(conditioning.referenceTextTokenIDs.dim(1) > 0)
        #expect(conditioning.resolvedLanguage == "english")
        #expect(conditioning.codecLanguageID == 3057)
    }

    @Test func iclPromptKeepsTalkerDtypeWithFloat32SpeakerEmbedding() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design",
            includeSpeechEncoder: true
        )
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }
        let talker = fixture.model.talker
        let bf16 = talker.parameters().flattened().map { ($0.0, $0.1.asType(.bfloat16)) }
        talker.update(parameters: ModuleParameters.unflattened(bf16))

        let refAudio = try loadTTSNetworkFixture(sampleRate: 24_000, maxSamples: 24_000)
        let prepared = try fixture.model.prepareReferenceConditioning(
            refAudio: refAudio,
            refText: "one two three four five",
            language: "English"
        )
        // The speaker encoder returns float32 embeddings.
        let conditioning = Qwen3TTSModel.Qwen3TTSReferenceConditioning(
            speakerEmbedding: MLXArray.ones([1, talker.getInputEmbeddings().weight.dim(-1)], dtype: .float32),
            referenceSpeechCodes: prepared.referenceSpeechCodes,
            referenceTextTokenIDs: prepared.referenceTextTokenIDs,
            resolvedLanguage: prepared.resolvedLanguage,
            codecLanguageID: prepared.codecLanguageID
        )

        let inputs = try fixture.model.prepareICLGenerationInputs(text: "one two", conditioning: conditioning)
        #expect(inputs.0.dtype == .bfloat16)
    }

    @Test func generateFromPreparedConditioningSupportsDirectAndStreamingCalls() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design",
            includeSpeechEncoder: true
        )
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }

        let refAudio = try loadTTSNetworkFixture(sampleRate: 24_000, maxSamples: 24_000)
        let conditioning = try fixture.model.prepareReferenceConditioning(
            refAudio: refAudio,
            refText: "one two three four five one two three four five",
            language: "English"
        )
        let parameters = GenerateParameters(
            maxTokens: 2,
            temperature: 0.7,
            topP: 0.95,
            repetitionPenalty: 1.0
        )

        MLXRandom.seed(0)
        let audio = try await fixture.model.generate(
            text: "target voice prompt one two three four five",
            conditioning: conditioning,
            generationParameters: parameters
        )
        #expect(audio.ndim == 1)
        #expect(audio.shape[0] > 0)

        MLXRandom.seed(0)
        let streamResult = try await collectQwen3TTSStream(
            fixture.model.generateStream(
                text: "target voice prompt one two three four five",
                conditioning: conditioning,
                generationParameters: parameters,
                streamingInterval: 0.05
            )
        )
        #expect(streamResult.tokenCount > 0)
        #expect(streamResult.infoCount == 1)
        #expect(streamResult.lastAudio != nil)
        #expect(streamResult.lastAudio?.ndim == 1)
    }

    @Test func rawReferenceAPIsStillWorkThroughTheCompatibilityWrapper() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "voice_design",
            includeSpeechEncoder: true
        )
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }

        let refSamples = try loadTTSNetworkFixture(sampleRate: 24_000, maxSamples: 24_000).asArray(Float.self)
        let parameters = GenerateParameters(
            maxTokens: 2,
            temperature: 0.7,
            topP: 0.95,
            repetitionPenalty: 1.0
        )

        MLXRandom.seed(0)
        let rawAudio = try await fixture.model.generate(
            text: "target voice prompt one two three four five",
            voice: nil,
            refAudio: (MLXArray(refSamples)).materialized(),
            refText: "one two three four five one two three four five",
            language: "English",
            generationParameters: parameters
        )
        #expect(rawAudio.ndim == 1)
        #expect(rawAudio.shape[0] > 0)

        MLXRandom.seed(0)
        let streamResult = try await collectQwen3TTSStream(
            fixture.model.generateStream(
                text: "target voice prompt one two three four five",
                voice: nil,
                refAudio: (MLXArray(refSamples)).materialized(),
                refText: "one two three four five one two three four five",
                language: "English",
                generationParameters: parameters,
                streamingInterval: 0.05
            )
        )
        #expect(streamResult.tokenCount > 0)
        #expect(streamResult.infoCount == 1)
        #expect(streamResult.lastAudio != nil)
        #expect(streamResult.lastAudio?.ndim == 1)
    }

    @Test func customVoiceRemainsSeparateFromReferenceConditioning() async throws {
        let fixture = try await makeTinyQwen3TTSModel(
            ttsModelType: "custom_voice",
            includeSpeechEncoder: false,
            speakerIDEntries: #""ryan": 100"#,
            dialectEntries: #""ryan": false"#
        )
        defer { cleanupTemporaryArtifactDirectory(fixture.tokenizerDirectory) }

        let parameters = GenerateParameters(
            maxTokens: 2,
            temperature: 0.7,
            topP: 0.95,
            repetitionPenalty: 1.0
        )

        let audio = try await fixture.model.generate(
            text: "target voice prompt one two three four five",
            voice: "ryan",
            refAudio: nil,
            refText: nil,
            language: "English",
            generationParameters: parameters
        )
        #expect(audio.ndim == 1)
        #expect(audio.shape[0] > 0)

        let refAudio = try loadTTSNetworkFixture(sampleRate: 24_000, maxSamples: 24_000)
        #expect(throws: AudioGenerationError.self) {
            try fixture.model.prepareReferenceConditioning(
                refAudio: refAudio,
                refText: "one two three four five one two three four five",
                language: "English"
            )
        }
    }
}

struct SopranoTextCleaningTests {

    @Test func tinyStreamingGenerationTransfersHiddenStates() async throws {
        let json = #"""
        {"hidden_size": 8, "num_hidden_layers": 1, "intermediate_size": 16,
         "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 4,
         "vocab_size": 64, "decoder_num_layers": 1, "decoder_dim": 8,
         "decoder_intermediate_dim": 16, "hop_length": 4, "n_fft": 16,
         "upscale": 4, "token_size": 16}
        """#
        let config = try JSONDecoder().decode(SopranoConfiguration.self, from: Data(json.utf8))
        let model = SopranoModel(config)
        let tokenizerDirectory = try makeTinyQwenTokenizerDirectory()
        defer { cleanupTemporaryArtifactDirectory(tokenizerDirectory) }
        model.tokenizer = try await AutoTokenizer.from(modelFolder: tokenizerDirectory)

        var audioCount = 0
        for try await event in model.generateStream(
            text: "hello", voice: nil, refAudio: nil, refText: nil, language: nil,
            generationParameters: GenerateParameters(maxTokens: 2, temperature: 0))
        {
            if case .audio(let audio) = event {
                #expect(audio.size > 0)
                #expect(audio.asArray(Float.self).allSatisfy { $0.isFinite })
                audioCount += 1
            }
        }
        #expect(audioCount == 1)
    }

    @Test func testTextCleaning() {
        // Test number normalization
        let text1 = "I have $100 and 50 cents."
        let cleaned1 = cleanTextForSoprano(text1)
        #expect(cleaned1.contains("one hundred dollars"), "Should expand dollar amounts")

        // Test abbreviations
        let text2 = "Dr. Smith went to the API conference."
        let cleaned2 = cleanTextForSoprano(text2)
        #expect(cleaned2.contains("doctor"), "Should expand Dr. to doctor")
        #expect(cleaned2.contains("a p i"), "Should expand API")

        // Test ordinals
        let text3 = "This is the 1st and 2nd test."
        let cleaned3 = cleanTextForSoprano(text3)
        #expect(cleaned3.contains("first"), "Should expand 1st to first")
        #expect(cleaned3.contains("second"), "Should expand 2nd to second")

        print("\u{001B}[32mText cleaning tests passed!\u{001B}[0m")
    }

    @Test func ordinalsReadAsOrdinals() {
        #expect(cleanTextForSoprano("July 4th") == "july fourth")
        #expect(cleanTextForSoprano("the 20th century") == "the twentieth century")
        #expect(cleanTextForSoprano("101st") == "one hundred first")
        #expect(cleanTextForSoprano("112th") == "one hundred twelfth")
        #expect(cleanTextForSoprano("100th") == "one hundredth")
        #expect(cleanTextForSoprano("10K") == "ten thousand")
        #expect(cleanTextForSoprano("25M") == "twenty five million")
    }

    @Test func dashesAndCurlyQuotesBecomeASCII() {
        #expect(cleanTextForSoprano("Wait\u{2014}what?") == "wait - what?")
        #expect(cleanTextForSoprano("I don\u{2019}t know.") == "i don't know.")
        #expect(cleanTextForSoprano("It\u{2018}s pages 10\u{2013}20.") == "it's pages ten-twenty.")
        #expect(cleanTextForSoprano("He said \u{201C}hi\u{201D}.") == "he said hi.")
    }

    @Test func accentedLettersKeepTheirBaseLetter() {
        #expect(cleanTextForSoprano("We met at the caf\u{00E9} on the corner.") == "we met at the cafe on the corner.")
        #expect(cleanTextForSoprano("A na\u{00EF}ve plan") == "a naive plan")
        #expect(cleanTextForSoprano("Jos\u{00E9} ordered cr\u{00E8}me br\u{00FB}l\u{00E9}e.") == "jose ordered creme brulee.")
    }

    @Test func decimalNumbersReadWithPoint() {
        #expect(cleanTextForSoprano("It is 3.14 approx.") == "it is three point fourteen approx.")
        #expect(cleanTextForSoprano("I have 2.5 liters") == "i have two point five liters")
        #expect(cleanTextForSoprano("version 2.0") == "version two point zero")
        #expect(cleanTextForSoprano("It costs $3.50 today.") == "it costs three dollars, fifty cents today.")
        #expect(cleanTextForSoprano("I have 5 cats") == "i have five cats")
    }

    @Test func comparisonOperatorsReadAsWholeOperators() {
        #expect(cleanTextForSoprano("x <= 5") == "x less than or equal to five")
        #expect(cleanTextForSoprano("y>=10.") == "y greater than or equal to ten.")
        #expect(cleanTextForSoprano("a < b") == "a less than b")
        #expect(cleanTextForSoprano("1 = 1") == "one equals one")
    }

    @Test func timesAreSpoken() {
        #expect(cleanTextForSoprano("Meet at 3:30 tomorrow.") == "meet at three thirty tomorrow.")
        #expect(cleanTextForSoprano("At 9:05 we eat.") == "at nine oh five we eat.")
        #expect(cleanTextForSoprano("At 3:00 we eat.") == "at three o'clock we eat.")
        #expect(cleanTextForSoprano("It is 14:00 now.") == "it is fourteen hundred now.")
        #expect(cleanTextForSoprano("It took 1:05:09 total.") == "it took one oh five oh nine total.")
    }

    @Test func phoneNumbersAreReadDigitByDigit() {
        #expect(
            cleanTextForSoprano("Call 555-123-4567 now.")
                == "call five five five, one two three, four five six seven now.")
        #expect(
            cleanTextForSoprano("Call (415) 555-0123 today.")
                == "call four one five, five five five, zero one two three today.")
        #expect(
            cleanTextForSoprano("Fax 555.123.4567.") == "fax five five five, one two three, four five six seven.")
        // Digits inside a longer number are not a phone number.
        #expect(
            cleanTextForSoprano("Order 12345 678 9012 shipped.")
                == "order twelve thousand three hundred forty five six hundred seventy eight nine thousand twelve shipped.")
    }

    @Test func fractionalSecondsAreSpoken() {
        let cases = [
            "1:00:00.5": "one oh oh zero point five",
            "1:05:00.5": "one oh five zero point five",
            "00:00:00.5": "zero oh oh zero point five",
            "1:05:01.5": "one oh five oh one point five",
            "1:05:10.5": "one oh five ten point five",
            "1:05:00": "one oh five",
        ]
        for (timestamp, expected) in cases {
            #expect(cleanTextForSoprano("It took \(timestamp) total.") == "it took \(expected) total.")
        }
    }
}

struct EchoTTSTests {

    @Test func proxySamplesStreamReleaseCancelsUpstreamProducer() async throws {
        let state = StreamCancellationState()
        let model = ProxyCancellationProbeModel(state: state)
        var stream: AsyncThrowingStream<[Float], Error>? = model.generateSamplesStream(
            text: "hi",
            voice: nil,
            refAudio: nil,
            refText: nil,
            language: nil
        )

        var iterator = stream?.makeAsyncIterator()
        let consumedOne = try await iterator?.next() != nil

        iterator = nil
        stream = nil

        var producerCancelled = state.wasCancelled
        for _ in 0 ..< 20 where !producerCancelled {
            try await Task.sleep(nanoseconds: 10_000_000)
            producerCancelled = state.wasCancelled
        }

        #expect(consumedOne)
        #expect(producerCancelled)
    }

    @Test func testTextNormalization() {
        let normalized = echoTtsNormalizeTextPrompt("Hello: world\nnew line")
        #expect(normalized.hasPrefix("[S1] "))
        #expect(normalized.contains(","))
        #expect(!normalized.contains("\n"))
    }

    @Test func testTokenizerEncode() {
        let tokens = echoTtsTokenizerEncode("hello", appendBOS: true, normalize: false)
        #expect(tokens.shape == [6])
        #expect(tokens[0].item(Int32.self) == 0)
    }

    @Test func testTextInputIDsAndMask() {
        let result = echoTtsTextInputIDsAndMask(
            ["hello", "world"],
            maxLength: 10,
            normalize: true,
            padToMax: true
        )
        #expect(result.inputIDs.shape == [2, 10])
        #expect(result.mask.shape == [2, 10])
        #expect(result.normalizedTexts.count == 2)
    }

    @Test func testEchoDiTForwardShapes() {
        let config = EchoDiTConfig(
            latentSize: 8,
            modelSize: 32,
            numLayers: 2,
            numHeads: 4,
            intermediateSize: 64,
            normEps: 1e-5,
            textVocabSize: 256,
            textModelSize: 32,
            textNumLayers: 1,
            textNumHeads: 4,
            textIntermediateSize: 64,
            speakerPatchSize: 2,
            speakerModelSize: 32,
            speakerNumLayers: 1,
            speakerNumHeads: 4,
            speakerIntermediateSize: 64,
            timestepEmbedSize: 16,
            adalnRank: 8
        )
        let model = EchoDiT(
            latentSize: config.latentSize,
            modelSize: config.modelSize,
            numLayers: config.numLayers,
            numHeads: config.numHeads,
            intermediateSize: config.intermediateSize,
            normEps: config.normEps,
            textVocabSize: config.textVocabSize,
            textModelSize: config.textModelSize,
            textNumLayers: config.textNumLayers,
            textNumHeads: config.textNumHeads,
            textIntermediateSize: config.textIntermediateSize,
            speakerPatchSize: config.speakerPatchSize,
            speakerModelSize: config.speakerModelSize,
            speakerNumLayers: config.speakerNumLayers,
            speakerNumHeads: config.speakerNumHeads,
            speakerIntermediateSize: config.speakerIntermediateSize,
            timestepEmbedSize: config.timestepEmbedSize,
            adalnRank: config.adalnRank
        )

        let x = MLXRandom.normal([1, 6, config.latentSize])
        let t = MLXArray([Float(0.7)])
        let textInputIDs = MLXArray([Int32(0), 1, 2, 3, 4]).reshaped([1, 5])
        let textMask = MLXArray([true, true, true, true, true]).reshaped([1, 5])
        let speakerLatent = MLXRandom.normal([1, 8, config.latentSize])
        let speakerMask = MLXArray.ones([1, 8], dtype: .bool)

        let kvText = model.getKVCacheText(textInputIDs, textMask: textMask)
        let kvSpeaker = model.getKVCacheSpeaker(speakerLatent)
        let output = model(
            x: x,
            t: t,
            textMask: textMask,
            speakerMask: speakerMask,
            kvCacheText: kvText,
            kvCacheSpeaker: kvSpeaker
        )

        #expect(output.shape == [1, 6, config.latentSize])
    }

    @Test func testSanitizeAndGenerateSmoke() throws {
        let config = makeTinyEchoTTSConfig()
        let model = EchoTTSModel(
            config: config,
            fishAE: CountingFishAE(),
            pcaState: EchoTTSPCAState(
                pcaComponents: MLXArray.eye(8, dtype: .float32),
                pcaMean: MLXArray.zeros([8], dtype: .float32),
                latentScale: 1
            )
        )

        let sanitized = model.sanitize(weights: [
            "cond_module.0.weight": MLXArray.zeros([1, 1], dtype: .float32),
            "pca_components": MLXArray.zeros([1], dtype: .float32),
        ])
        #expect(sanitized["model.condModule.layers.0.weight"] != nil)
        #expect(sanitized["model.pca_components"] == nil)

        let result = try model.generateDetailed(
            text: "hi",
            refAudio: nil,
            rngSeed: 0,
            numSteps: 1,
            sequenceLength: 4
        )
        #expect(model.sampleRate == 44_100)
        #expect(result.audio.shape[0] > 0)
    }

    @Test func generateDetailedCancellationStopsBeforeDecode() async throws {
        let codec = CountingFishAE()
        let model = EchoTTSModel(
            config: makeTinyEchoTTSConfig(sequenceLength: 32),
            fishAE: codec,
            pcaState: EchoTTSPCAState(
                pcaComponents: MLXArray.eye(8, dtype: .float32),
                pcaMean: MLXArray.zeros([8], dtype: .float32),
                latentScale: 1
            )
        )

        let task = Task {
            try model.generateDetailed(
                text: "hi",
                refAudio: nil,
                rngSeed: 0,
                numSteps: 20_000,
                sequenceLength: 32
            )
        }

        try await Task.sleep(nanoseconds: 10_000_000)
        task.cancel()

        let cancelled: Bool
        do {
            _ = try await task.value
            cancelled = false
        } catch is CancellationError {
            cancelled = true
        } catch {
            Issue.record("Unexpected error while cancelling Echo generation: \(error)")
            cancelled = false
        }

        var decodeCount = codec.decodeCount
        for _ in 0 ..< 10 where decodeCount == 0 {
            try await Task.sleep(nanoseconds: 10_000_000)
            decodeCount = codec.decodeCount
        }

        #expect(cancelled)
        #expect(decodeCount == 0)
    }

    @Test func testDeleteBlockwiseModules() throws {
        let config = EchoTTSConfig(
            deleteBlockwiseModules: true,
            dit: EchoDiTConfig(
                latentSize: 8,
                modelSize: 32,
                numLayers: 2,
                numHeads: 4,
                intermediateSize: 64,
                normEps: 1e-5,
                textVocabSize: 256,
                textModelSize: 32,
                textNumLayers: 1,
                textNumHeads: 4,
                textIntermediateSize: 64,
                speakerPatchSize: 2,
                speakerModelSize: 32,
                speakerNumLayers: 1,
                speakerNumHeads: 4,
                speakerIntermediateSize: 64,
                timestepEmbedSize: 16,
                adalnRank: 8
            ),
            sampler: EchoTTSSamplerConfig(numSteps: 1, sequenceLength: 4)
        )
        let model = EchoTTSModel(config: config)

        let sanitized = model.sanitize(weights: [
            "latent_encoder.in_proj.weight": MLXArray.zeros([1, 1], dtype: .float32),
            "blocks.0.attention.wk_latent.weight": MLXArray.zeros([1, 1], dtype: .float32),
            "blocks.0.attention.wv_latent.weight": MLXArray.zeros([1, 1], dtype: .float32),
            "out_proj.weight": MLXArray.zeros([8, 32], dtype: .float32),
        ])
        #expect(sanitized["model.outProj.weight"] != nil)
        #expect(!sanitized.keys.contains(where: { $0.contains("latent_encoder") }))
        #expect(!sanitized.keys.contains(where: { $0.contains("wk_latent") }))
        #expect(!sanitized.keys.contains(where: { $0.contains("wv_latent") }))

        #expect(throws: AudioGenerationError.self) {
            try model.model.getKVCacheLatent(MLXArray.zeros([1, 0, 8], dtype: .float32))
        }

        #expect(throws: AudioGenerationError.self) {
            try model.generateLatents(text: "hi", blockSizes: [2], numSteps: 1, sequenceLength: 4)
        }
    }
}

struct FishSpeechTests {

    @Test func testConfigDecodesQuantizationAlias() throws {
        let data = Data(
            """
            {
              "model_type": "fish_qwen3_omni",
              "quantization_config": {
                "group_size": 64,
                "bits": 4
              }
            }
            """.utf8
        )

        let config = try JSONDecoder().decode(FishSpeechConfig.self, from: data)

        #expect(config.modelType == "fish_qwen3_omni")
        #expect(config.sampleRate == 44_100)
        #expect(config.quantization == BaseConfiguration.Quantization(groupSize: 64, bits: 4))
    }

    @Test func testConversationEncodingInterleavesSemanticAndCodebookRows() {
        let tokenizer = FakeFishTokenizer()
        let codes = MLXArray([Int32(1), 2, 10, 20]).reshaped([2, 2])
        let conversation = FishSpeechConversation(messages: [
            FishSpeechMessage(
                role: .assistant,
                parts: [
                    .text(FishSpeechTextPart(text: "hi")),
                    .vq(FishSpeechVQPart(codes)),
                ],
                addIMStart: true,
                addIMEnd: true,
                modality: .voice
            )
        ])

        let encoded = conversation.encodeForInference(tokenizer: tokenizer, numCodebooks: 2)

        #expect(encoded.shape == [3, 6])
        #expect(encoded[0].asArray(Int32.self) == [11, 13, 14, 1_001, 1_002, 12])
        #expect(encoded[1].asArray(Int32.self) == [0, 0, 0, 1, 2, 0])
        #expect(encoded[2].asArray(Int32.self) == [0, 0, 0, 10, 20, 0])
    }

    @Test func testSpeakerSplitAndBatching() {
        let text = "<|speaker:0|>hello\n<|speaker:1|>world\n<|speaker:2|>again"
        let turns = fishSpeechSplitTextBySpeaker(text)
        let batches = fishSpeechGroupTurnsIntoBatches(turns, maxSpeakers: 2, maxBytes: 1_000)

        #expect(turns == ["<|speaker:0|>hello", "<|speaker:1|>world", "<|speaker:2|>again"])
        #expect(batches == ["<|speaker:0|>hello\n<|speaker:1|>world", "<|speaker:2|>again"])
    }

    @Test func testPlainTextBatchingHonorsByteLimit() {
        let text = "  one  two\nthree 四五六七 eight  "
        let batches = fishSpeechSplitTextIntoBatches(text, maxBytes: 10)

        #expect(batches.joined() == text)
        #expect(batches.allSatisfy { $0.lengthOfBytes(using: .utf8) <= 10 })
    }

    @Test func testPlainTextBatchingPreservesGraphemesAndSkipsWhitespaceOnlyBatches() {
        let decomposedE = "e\u{301}"
        let text = " " + String(repeating: "a", count: 38) + decomposedE + " tail"
        let batches = fishSpeechSplitTextIntoBatches(text, maxBytes: 40)

        #expect(batches.joined() == text)
        #expect(batches.allSatisfy { !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty })
        #expect(batches.contains(where: { $0.contains(decomposedE) }))
        #expect(!batches.contains(where: { $0 == "e" || $0 == "\u{301}" }))
    }

    @Test func testPlainTextBatchingBoundsOversizedGrapheme() {
        let text = "e" + String(repeating: "\u{301}", count: 50)
        let batches = fishSpeechSplitTextIntoBatches(text, maxBytes: 40)

        #expect(batches.joined() == text)
        #expect(batches.allSatisfy { $0.lengthOfBytes(using: .utf8) <= 40 })
    }

    @Test func testGenerationBatchesSplitLongSpeakerTurnsWithMarker() {
        let marker = "<|speaker:0|>"
        let payload = Array(repeating: "word", count: 30).joined(separator: " ")
        let batches = fishSpeechGenerationBatches(marker + payload, maxBytes: 40)

        #expect(batches.count > 1)
        #expect(batches.allSatisfy { $0.hasPrefix(marker) })
        #expect(batches.allSatisfy { $0.lengthOfBytes(using: .utf8) <= 40 })
        #expect(batches.map { String($0.dropFirst(marker.count)) }.joined() == payload)
    }

    @Test func testGenerationBatchesDropWhitespaceOnlySlices() {
        let text = String(repeating: " ", count: 41) + "speak this"
        let batches = fishSpeechGenerationBatches(text, maxBytes: 40)

        #expect(batches.allSatisfy {
            !$0.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        })
        #expect(batches.joined().trimmingCharacters(in: .whitespacesAndNewlines) == "speak this")
    }

    @Test func testStreamingChunkBytesRejectsInvalidIntervals() throws {
        #expect(try fishSpeechStreamingChunkBytes(interval: 2) == 80)
        #expect(try fishSpeechStreamingChunkBytes(interval: 1_000) == 2_400)
        #expect(throws: AudioGenerationError.self) {
            try fishSpeechStreamingChunkBytes(interval: .infinity)
        }
        #expect(throws: AudioGenerationError.self) {
            try fishSpeechStreamingChunkBytes(interval: .nan)
        }
        #expect(throws: AudioGenerationError.self) {
            try fishSpeechStreamingChunkBytes(interval: 0)
        }
    }

    @Test func testSanitizeRemapsFishWeightPrefixes() {
        let model = FishSpeechModel(config: makeTinyFishSpeechConfig())
        let sanitized = model.sanitize(weights: [
            "text_model.model.embeddings.weight": MLXArray.zeros([1, 1], dtype: .float32),
            "audio_decoder.codebook_embeddings.weight": MLXArray.zeros([1, 1], dtype: .float32),
            "audio_decoder.layers.0.attention.wqkv.weight": MLXArray.zeros([1, 1], dtype: .float32),
            "model.norm.weight": MLXArray.zeros([1], dtype: .float32),
        ])

        #expect(sanitized["model.embeddings.weight"] != nil)
        #expect(sanitized["model.codebook_embeddings.weight"] != nil)
        #expect(sanitized["model.fast_layers.0.attention.wqkv.weight"] != nil)
        #expect(sanitized["model.norm.weight"] != nil)
    }

    @Test func testCachedTokenizerMatchesReferenceSpecialTokenEncoding() async throws {
        let modelURL = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".cache/huggingface/hub/mlx-audio/mlx-community_fish-audio-s2-pro-8bit")
        guard FileManager.default.fileExists(atPath: modelURL.path) else { return }

        let tokenizer = try await FishSpeechTokenizer.fromModelDirectory(modelURL)

        #expect(
            tokenizer.encode("\(fishSpeechIMEndToken)\n", addSpecialTokens: false)
                == [151_645, 198]
        )
        #expect(
            tokenizer.encode(
                "\(fishSpeechIMStartToken)assistant\n\(fishSpeechVoiceModalityToken)",
                addSpecialTokens: false
            ) == [151_644, 77_091, 198, 151_673]
        )
    }

    @Test func testCachedConversationPromptMatchesReference() async throws {
        let modelURL = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".cache/huggingface/hub/mlx-audio/mlx-community_fish-audio-s2-pro-8bit")
        guard FileManager.default.fileExists(atPath: modelURL.path) else { return }

        let tokenizer = try await FishSpeechTokenizer.fromModelDirectory(modelURL)
        let conversation = FishSpeechConversation(messages: [
            FishSpeechMessage(
                role: .system,
                parts: [.text(FishSpeechTextPart(text: "convert the provided text to speech"))],
                addIMStart: true,
                addIMEnd: true,
                modality: nil
            ),
            FishSpeechMessage(
                role: .user,
                parts: [.text(FishSpeechTextPart(text: "This is a Fish S2 Pro generation test from the Swift port."))],
                addIMStart: true,
                addIMEnd: true,
                modality: nil
            ),
            FishSpeechMessage(
                role: .assistant,
                parts: [],
                addIMStart: true,
                addIMEnd: false,
                modality: .voice
            ),
        ])

        let prompt = conversation.encodeForInference(tokenizer: tokenizer, numCodebooks: 10)

        #expect(prompt.shape == [11, 34])
        #expect(prompt[0].asArray(Int32.self) == [
            151_644, 8_948, 198, 14_166, 279, 3_897, 1_467, 311, 8_806, 151_645, 198,
            151_644, 872, 198, 1_986, 374, 264, 16_608, 328, 17, 1_298, 9_471, 1_273,
            504, 279, 23_670, 2_635, 13, 151_645, 198, 151_644, 77_091, 198, 151_673,
        ])
    }

    @Test func testCachedFirstGreedyStepMatchesReference() async throws {
        let modelURL = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".cache/huggingface/hub/mlx-audio/mlx-community_fish-audio-s2-pro-8bit")
        guard FileManager.default.fileExists(atPath: modelURL.path) else { return }

        let model = try await FishSpeechModel.fromPretrained()
        let tokenizer = try #require(model.tokenizer)
        let semanticBias = try #require(model.semanticLogitBias)

        var conversation = FishSpeechConversation()
        conversation.append(FishSpeechMessage(
            role: .system,
            parts: [.text(FishSpeechTextPart(text: "convert the provided text to speech"))],
            addIMStart: true,
            addIMEnd: true,
            modality: nil
        ))
        conversation.append(FishSpeechMessage(
            role: .user,
            parts: [.text(FishSpeechTextPart(text: "This is a Fish S2 Pro generation test from the Swift port."))],
            addIMStart: true,
            addIMEnd: true,
            modality: nil
        ))
        conversation.append(FishSpeechMessage(
            role: .assistant,
            parts: [],
            addIMStart: true,
            addIMEnd: false,
            modality: .voice
        ))

        let prompt = conversation.encodeForInference(tokenizer: tokenizer, numCodebooks: model.model.numCodebooks)
            .expandedDimensions(axis: 0)
        let cache = model.model.makeCache()
        let result = model.model(prompt, cache: cache)
        let logits = result.logits[0..., (result.logits.dim(1) - 1)..<result.logits.dim(1), 0...]
            .squeezed(axis: 1)
        let biased = logits + semanticBias.asType(logits.dtype)
        func firstMax(_ logits: MLXArray) -> MLXArray {
            let maxValues = MLX.max(logits, axis: -1, keepDims: true)
            var indices = MLXArray(0 ..< logits.dim(logits.ndim - 1)).reshaped([1, -1]).asType(.int32)
            if logits.ndim > 1 {
                indices = MLX.broadcast(indices, to: logits.shape)
            }
            let firstMaxIndices = MLX.where(logits .== maxValues, indices, MLXArray(Int32.max))
            return MLX.min(firstMaxIndices, axis: -1).asType(.int32)
        }

        let greedy = firstMax(biased)
        let sorted = argSort(-biased, axis: -1)
        eval(greedy, sorted)

        let firstToken = Int(greedy.item(Int32.self))
        let top10 = Array(sorted[0].asArray(Int32.self).prefix(10)).map(Int.init)

        let semanticCode = clip(
            greedy - Int32(model.config.semanticStartTokenID),
            min: 0,
            max: Int32(model.config.audioDecoderConfig.vocabSize - 1)
        ).asType(.int32)
        var codebooks = [Int(semanticCode.item(Int32.self))]
        let fastCache = model.model.makeFastCache()
        let fastPrefill = model.model.fastForwardCached(
            result.hiddenStates[0..., (result.hiddenStates.dim(1) - 1)..<result.hiddenStates.dim(1), 0...]
                .squeezed(axis: 1),
            cache: fastCache
        )
        eval(fastPrefill)
        var fastHidden = model.model.fastEmbeddings(semanticCode)
        for _ in 0 ..< (model.model.numCodebooks - 1) {
            let residualLogits = model.model.fastForwardCached(fastHidden, cache: fastCache)
            let residualToken = firstMax(residualLogits).asType(.int32)
            eval(residualToken)
            codebooks.append(Int(residualToken.item(Int32.self)))
            fastHidden = model.model.fastEmbeddings(residualToken)
        }

        #expect(result.logits.dtype == .bfloat16)
        #expect(result.hiddenStates.dtype == .bfloat16)
        #expect(model.model.embeddings.weight.dtype == .uint32)
        #expect(firstToken == 153_005)
        #expect(top10 == [153_005, 153_352, 154_140, 155_645, 153_743, 154_165, 154_636, 153_616, 155_380, 155_668])
        #expect(codebooks == [1327, 917, 130, 446, 138, 836, 850, 370, 643, 383])
    }
}

@Suite("Echo TTS Network Tests", .serialized)
struct EchoTTSNetworkTests {

    @Test func echoTTSBaseLoadsConfiguredCodecAndGeneratesAudio() async throws {
        let env = ProcessInfo.processInfo.environment
        guard env["MLXAUDIO_ENABLE_NETWORK_TESTS"] == "1" else {
            print("Skipping network Echo TTS test. Set MLXAUDIO_ENABLE_NETWORK_TESTS=1 to enable.")
            return
        }

        let repo = env["MLXAUDIO_ECHO_TTS_REPO"] ?? "mlx-community/echo-tts-base"
        let model = try await EchoTTSModel.fromPretrained(repo)
        let refAudio = try loadTTSNetworkFixture(sampleRate: model.sampleRate, maxSamples: model.sampleRate / 4)

        if repo == "mlx-community/echo-tts-base" {
            #expect(model.config.fishCodecRepo == "jordand/fish-s1-dac-min")
        }

        let result = try model.generateDetailed(
            text: "hello",
            refAudio: refAudio,
            rngSeed: 0,
            numSteps: 1,
            sequenceLength: 8
        )

        #expect(result.audio.shape[0] > 0)
        #expect(result.info.generationTokenCount == 8)
        #expect(model.fishAE != nil)
        #expect(model.pcaState != nil)
    }
}

// MARK: - KittenTTS Tests

@Suite("KittenTTS")
struct KittenTTSTests {
    @Test func textCleanerMapsIPASymbols() {
        let tokens = KittenTTSTextCleaner.cleanText("hello")
        #expect(tokens.count == 5)
        #expect(tokens.allSatisfy { $0 >= 0 })

        let ipaTokens = KittenTTSTextCleaner.cleanText("həlˈoʊ")
        #expect(ipaTokens.count > 0)
        #expect(ipaTokens.allSatisfy { $0 >= 0 })
    }

    @Test func configDecodesFromJSON() throws {
        let json = """
        {
            "model_type": "kitten_tts",
            "hidden_dim": 128, "max_conv_dim": 256, "max_dur": 50,
            "n_layer": 2, "n_mels": 80, "n_token": 178, "style_dim": 128,
            "text_encoder_kernel_size": 5, "asr_res_dim": 64, "sample_rate": 24000,
            "plbert": {
                "num_hidden_layers": 12, "num_attention_heads": 12,
                "hidden_size": 768, "intermediate_size": 2048,
                "max_position_embeddings": 512, "embedding_size": 128,
                "inner_group_num": 1, "num_hidden_groups": 1,
                "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
                "type_vocab_size": 2, "layer_norm_eps": 1e-12
            },
            "istftnet": {
                "resblock_kernel_sizes": [3, 3], "upsample_rates": [10, 6],
                "upsample_initial_channel": 256,
                "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]],
                "upsample_kernel_sizes": [20, 12],
                "gen_istft_n_fft": 20, "gen_istft_hop_size": 5
            },
            "voice_aliases": {"Bella": "expr-voice-2-f"},
            "voices_path": "voices.npz"
        }
        """.data(using: .utf8)!
        let config = try JSONDecoder().decode(KittenTTSConfig.self, from: json)
        #expect(config.modelType == "kitten_tts")
        #expect(config.sampleRate == 24000)
        #expect(config.hiddenDim == 128)
        #expect(config.plbert.numHiddenLayers == 12)
        #expect(config.istftnet.upsampleRates == [10, 6])
        #expect(config.voiceAliases?["Bella"] == "expr-voice-2-f")
    }

    @Test func textCleanerHandlesSpecialCharacters() {
        let empty = KittenTTSTextCleaner.cleanText("")
        #expect(empty.isEmpty)

        let punctuation = KittenTTSTextCleaner.cleanText("Hello, world!")
        #expect(punctuation.count == "Hello, world!".count)

        let unknown = KittenTTSTextCleaner.cleanText("日本語")
        #expect(unknown.isEmpty)
    }

    @Test func textCleanerSymbolTableIsComplete() {
        let symbolTable = KittenTTSTextCleaner.symbolToIndex
        #expect(symbolTable.count >= 170)
        #expect(symbolTable["$"] == 0)
        #expect(symbolTable[";"] == 1)
        #expect(symbolTable["A"] != nil)
        #expect(symbolTable["ɑ"] != nil)
        #expect(symbolTable["ᵻ"] != nil)
    }

    @Test func configDefaultValues() throws {
        let minimalJSON = """
        {
            "model_type": "kitten_tts",
            "hidden_dim": 128, "max_conv_dim": 256, "max_dur": 50,
            "n_layer": 2, "n_mels": 80, "n_token": 178, "style_dim": 128,
            "text_encoder_kernel_size": 5, "asr_res_dim": 64,
            "plbert": {
                "num_hidden_layers": 12, "num_attention_heads": 12,
                "hidden_size": 768, "intermediate_size": 2048,
                "max_position_embeddings": 512, "embedding_size": 128,
                "inner_group_num": 1, "num_hidden_groups": 1,
                "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
                "type_vocab_size": 2, "layer_norm_eps": 1e-12
            },
            "istftnet": {
                "resblock_kernel_sizes": [3, 3], "upsample_rates": [10, 6],
                "upsample_initial_channel": 256,
                "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]],
                "upsample_kernel_sizes": [20, 12],
                "gen_istft_n_fft": 20, "gen_istft_hop_size": 5
            }
        }
        """.data(using: .utf8)!
        let config = try JSONDecoder().decode(KittenTTSConfig.self, from: minimalJSON)
        #expect(config.sampleRate == 24000)
        #expect(config.voicesPath == "voices.npz")
        #expect(config.voiceAliases == nil)
        #expect(config.speedPriors == nil)
        #expect(config.decoderOutDim == nil)
    }

    @Test func voiceAliasResolution() throws {
        let config = try JSONDecoder().decode(KittenTTSConfig.self, from: """
        {
            "model_type": "kitten_tts",
            "hidden_dim": 128, "max_conv_dim": 256, "max_dur": 50,
            "n_layer": 2, "n_mels": 80, "n_token": 178, "style_dim": 128,
            "text_encoder_kernel_size": 5, "asr_res_dim": 64,
            "voice_aliases": {"Bella": "expr-voice-2-f", "Luna": "expr-voice-3-f"},
            "plbert": {
                "num_hidden_layers": 12, "num_attention_heads": 12,
                "hidden_size": 768, "intermediate_size": 2048,
                "max_position_embeddings": 512, "embedding_size": 128,
                "inner_group_num": 1, "num_hidden_groups": 1,
                "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
                "type_vocab_size": 2, "layer_norm_eps": 1e-12
            },
            "istftnet": {
                "resblock_kernel_sizes": [3, 3], "upsample_rates": [10, 6],
                "upsample_initial_channel": 256,
                "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5]],
                "upsample_kernel_sizes": [20, 12],
                "gen_istft_n_fft": 20, "gen_istft_hop_size": 5
            }
        }
        """.data(using: .utf8)!)
        #expect(config.voiceAliases?["Bella"] == "expr-voice-2-f")
        #expect(config.voiceAliases?["Luna"] == "expr-voice-3-f")
        #expect(config.voiceAliases?["Hugo"] == nil)
    }

    @Test func factoryInfersKittenModelType() throws {
        let resolved = TTS.resolveModelType(modelRepo: "mlx-community/kitten-tts-nano-0.8-8bit")
        #expect(resolved == "kitten_tts")
        let resolved2 = TTS.resolveModelType(modelRepo: "mlx-community/kitten-tts-mini-0.8")
        #expect(resolved2 == "kitten_tts")
    }
}

/// A randomly initialized Breeze model small enough for unit tests. It has no
/// text or audio tokenizer, so it can only be driven from prompt embeddings.
private func makeTinyBreezeModel() throws -> BreezeTTSModel {
    let json = """
    {
      "model_type": "breeze",
      "audio_num_codebooks": 4,
      "audio_vocab_size": 19,
      "audio_embed_size": 8,
      "text_vocab_size": 32,
      "codec_config": {"sampling_rate": 24000, "codebook_size": 16},
      "backbone_config": {
        "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "vocab_size": 32, "max_position_embeddings": 128
      },
      "depth_decoder_config": {
        "vocab_size": 19, "num_codebooks": 4, "audio_embed_size": 8,
        "backbone_hidden_size": 8, "hidden_size": 8, "num_hidden_layers": 1,
        "intermediate_size": 16, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 4
      },
      "text_encoder_config": {
        "vocab_size": 32, "hidden_size": 8, "intermediate_size": 16,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
        "head_dim": 4, "eoi_token_index": 31, "sliding_window": 4,
        "layer_types": ["full_attention"]
      }
    }
    """
    let config = try JSONDecoder().decode(BreezeTTSConfig.self, from: Data(json.utf8))
    return BreezeTTSModel(config: config)
}

/// A tiny model whose first-codebook head makes end-of-speech vanishingly
/// unlikely, so generations run to their frame limit, while leaving several
/// tokens plausible so that sampling still depends on the random state.
private func makeTinyBreezeModelWithoutEarlyEOS() throws -> BreezeTTSModel {
    let model = try makeTinyBreezeModel()
    // Rows 2j and 2j+1 score +8h[j] and -8h[j]. The backbone output is
    // RMS-normalized over 8 values, so some |h[j]| >= 1 and the best codec
    // token outscores end-of-speech, whose row is zero, by at least 8.
    var rows = [Float](repeating: 0, count: 20 * 8)
    for j in 0..<8 {
        rows[(2 * j) * 8 + j] = 8
        rows[(2 * j + 1) * 8 + j] = -8
    }
    try model.update(parameters: ModuleParameters.unflattened([
        ("lm_head.weight", MLXArray(rows).reshaped([20, 8])),
        ("depth_decoder.codebooks_head.weight", MLXRandom.normal([3, 8, 19], key: MLXRandom.key(3))),
    ]))
    return model
}

/// Prompt embeddings for the tiny model, standing in for the tokenizers:
/// one fixed prompt with the instruction and another without it.
private func tinyPrompt(_ instruction: String?, key: UInt64) -> MLXArray {
    instruction == nil
        ? MLXRandom.normal([1, 4, 8], key: MLXRandom.key(key + 100))
        : MLXRandom.normal([1, 5, 8], key: MLXRandom.key(key))
}

/// Makes a generator through `makeGenerator`, as the public API does, with
/// ``tinyPrompt`` in place of the tokenizers. `cfgScale: nil` uses the
/// model's ``BreezeTTSModel/cfgScale``.
private func makeTinyGenerator(
    _ model: BreezeTTSModel,
    promptKey: UInt64,
    instruction: String?,
    cfgScale: Float? = nil,
    seed: UInt64,
    maxFrames: Int,
    temperature: Float = 0.9,
    topK: Int = 50
) throws -> BreezeGenerator {
    try model.makeGenerator(
        instruction: instruction,
        parameters: GenerateParameters(
            maxTokens: maxFrames, temperature: temperature, topP: 1, topK: topK, seed: seed
        ),
        cfgScale: cfgScale
    ) { tinyPrompt($0, key: promptKey) }
}

private func runToEnd(_ generator: BreezeGenerator) -> [[Int32]] {
    while generator.step() != nil {}
    return generator.frames
}

@Suite("BreezeTTS")
struct BreezeTTSTests {
    @Test func configKeepsWrapperAudioValuesSeparateFromBackboneValues() throws {
        let json = """
        {
          "model_type": "breeze",
          "audio_num_codebooks": 16,
          "audio_vocab_size": 2051,
          "audio_embed_size": 2048,
          "text_vocab_size": 262158,
          "audio_token_id": 262144,
          "audio_eos_token_id": 262145,
          "codec_config": {
            "sampling_rate": 24000,
            "codebook_size": 2048
          },
          "backbone_config": {
            "model_type": "qwen3",
            "vocab_size": 151936,
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 28,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 0.00001,
            "max_position_embeddings": 40960,
            "rope_theta": 500000
          },
          "depth_decoder_config": {
            "vocab_size": 2051,
            "num_codebooks": 16,
            "hidden_size": 1024,
            "num_hidden_layers": 12,
            "intermediate_size": 8192,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "head_dim": 128
          },
          "text_encoder_config": {
            "vocab_size": 262158,
            "hidden_size": 1152,
            "intermediate_size": 6912,
            "num_hidden_layers": 26,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "rms_norm_eps": 0.000001,
            "eoi_token_index": 262145,
            "sliding_window": 512,
            "layer_types": ["full_attention"]
          }
        }
        """

        let config = try JSONDecoder().decode(BreezeTTSConfig.self, from: Data(json.utf8))

        #expect(config.modelType == "breeze")
        #expect(config.numCodebooks == 16)
        #expect(config.audioVocabSize == 2051)
        #expect(config.codecVocabSize == 2048)
        #expect(config.sampleRate == 24_000)
        #expect(config.backboneConfig.vocabSize == 151_936)
        #expect(config.backboneConfig.hiddenSize == 2_048)
        #expect(config.depthDecoderConfig.hiddenSize == 1_024)
        #expect(config.textEncoderConfig.hiddenSize == 1_152)
        #expect(config.textEncoderConfig.layerTypes == ["full_attention"])
    }

    @Test func factoryInfersBreezeModelType() {
        #expect(TTS.resolveModelType(modelRepo: "mlx-community/Breeze-TTS-2-mlx-4bit") == "breeze")
        #expect(TTS.resolveModelType(modelRepo: "anything", modelType: "breeze_tts") == "breeze_tts")
    }

    @Test func textEncoderKeepsSequenceShape() throws {
        let config = try JSONDecoder().decode(BreezeTextEncoderConfig.self, from: Data("""
        {
          "vocab_size": 32,
          "hidden_size": 16,
          "intermediate_size": 32,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 8,
          "eoi_token_index": 31,
          "sliding_window": 4,
          "layer_types": ["sliding_attention", "full_attention"]
        }
        """.utf8))
        let encoder = BreezeTTSTextEncoder(config: config)
        let output = encoder(MLXArray([1, 2, 31, 3]).reshaped([1, 4]))
        eval(output)
        #expect(output.shape == [1, 4, 16])
    }

    @Test func slidingTextMaskRestrictsDistantKeys() {
        let mask = breezeTextAttentionMask(length: 5, layerType: "sliding_attention", slidingWindow: 3)!
        let values = mask.asArray(Bool.self)
        #expect(mask.shape == [1, 1, 5, 5])
        #expect(mask.dtype == .bool)
        #expect(values[0])
        #expect(!values[4])
    }

    @Test func textAttentionUsesPerLayerRopeParameters() throws {
        let config = try JSONDecoder().decode(BreezeTextEncoderConfig.self, from: Data("""
        {
          "hidden_size": 16,
          "num_hidden_layers": 2,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 8,
          "layer_types": ["sliding_attention", "full_attention"],
          "rope_parameters": {
            "full_attention": {"factor": 8.0, "rope_theta": 1000000, "rope_type": "linear"},
            "sliding_attention": {"rope_theta": 10000, "rope_type": "default"}
          }
        }
        """.utf8))
        let x = MLX.sin(MLXArray(0..<96).asType(.float32)).reshaped([1, 2, 6, 8])
        let sliding = BreezeTTSTextAttention(config: config, layerIndex: 0).rope(x)
        let full = BreezeTTSTextAttention(config: config, layerIndex: 1).rope(x)
        let expectedSliding = RoPE(dimensions: 8, traditional: false, base: 10_000, scale: 1)(x)
        let expectedFull = RoPE(dimensions: 8, traditional: false, base: 1_000_000, scale: 0.125)(x)
        #expect(allClose(sliding, expectedSliding).item(Bool.self))
        #expect(allClose(full, expectedFull).item(Bool.self))
    }

    @Test func audioEmbeddingSumsAllCodebooks() {
        let embedding = BreezeAudioEmbedding(
            numCodebooks: 3,
            vocabSize: 8,
            audioEmbedSize: 4,
            hiddenSize: 4
        )
        let output = embedding(MLXArray([1, 2, 3]).reshaped([1, 1, 3]))
        eval(output)
        #expect(output.shape == [1, 1, 4])
    }

    @Test func depthDecoderSelectsOneHeadPerCodebook() throws {
        let config = try JSONDecoder().decode(BreezeDepthDecoderConfig.self, from: Data("""
        {
          "vocab_size": 8,
          "num_codebooks": 3,
          "audio_embed_size": 4,
          "backbone_hidden_size": 4,
          "hidden_size": 4,
          "num_hidden_layers": 1,
          "intermediate_size": 8,
          "num_attention_heads": 1,
          "num_key_value_heads": 1,
          "head_dim": 4
        }
        """.utf8))
        let decoder = BreezeDepthDecoder(config: config)
        let first = decoder.nextLogits(
            tokenIDs: MLXArray([0, 1]).reshaped([1, 2]),
            backboneHiddenState: MLXArray.zeros([1, 4])
        )
        let second = decoder.nextLogits(
            tokenIDs: MLXArray([0, 1, 2]).reshaped([1, 3]),
            backboneHiddenState: MLXArray.zeros([1, 4])
        )
        eval(first, second)
        #expect(first.shape == [1, 8])
        #expect(second.shape == [1, 8])
    }

    @Test func depthDecoderCachedStepsMatchFullPrefix() throws {
        let config = try JSONDecoder().decode(BreezeDepthDecoderConfig.self, from: Data("""
        {
          "vocab_size": 8,
          "num_codebooks": 4,
          "audio_embed_size": 4,
          "backbone_hidden_size": 6,
          "hidden_size": 8,
          "num_hidden_layers": 2,
          "intermediate_size": 16,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 4
        }
        """.utf8))
        let decoder = BreezeDepthDecoder(config: config)
        try decoder.update(parameters: ModuleParameters.unflattened([
            ("codebooks_head.weight", MLXRandom.normal([3, 8, 8], key: MLXRandom.key(1)))
        ]))
        let hidden = MLXRandom.normal([1, 6], key: MLXRandom.key(2))
        let tokens: [Int32] = [5, 2, 7]

        let cache = decoder.model.makeCache()
        decoder.startFrame(backboneHiddenState: hidden, cache: cache)
        for head in 0..<tokens.count {
            let prefix = [Int32(0)] + tokens[...head]
            let full = decoder.nextLogits(
                tokenIDs: MLXArray(prefix).reshaped([1, prefix.count]),
                backboneHiddenState: hidden
            )
            let stepped = decoder.stepLogits(
                cache: cache,
                headIndex: head,
                tokenID: MLXArray([tokens[head]])
            )
            eval(full, stepped)
            #expect(stepped.shape == [1, 8])
            #expect(allClose(full, stepped, atol: 1e-4).item(Bool.self))
        }
    }

    /// The compiled steps (lark-vm9.12) give the cached steps' logits, keys
    /// and values bit for bit, in bfloat16 as the checkpoints run, with
    /// plain weights and with mxfp8 ones, whose query, key and value
    /// projections the compiled steps fuse.
    @Test(arguments: [false, true])
    func depthDecoderCompiledStepsMatchCachedSteps(quantized: Bool) throws {
        let config = try JSONDecoder().decode(BreezeDepthDecoderConfig.self, from: Data("""
        {
          "vocab_size": 16,
          "num_codebooks": 5,
          "audio_embed_size": 32,
          "backbone_hidden_size": 64,
          "hidden_size": 64,
          "num_hidden_layers": 2,
          "intermediate_size": 128,
          "num_attention_heads": 2,
          "num_key_value_heads": 1,
          "head_dim": 32
        }
        """.utf8))
        let decoder = BreezeDepthDecoder(config: config)
        try decoder.update(parameters: ModuleParameters.unflattened([
            ("codebooks_head.weight", MLXRandom.normal([4, 64, 16], key: MLXRandom.key(1)))
        ]))
        _ = decoder.apply(map: { $0.asType(.bfloat16) })
        if quantized {
            quantize(model: decoder.model, groupSize: 32, bits: 8, mode: .mxfp8)
            #expect(BreezeCompiledDepthSteps.fuse([
                decoder.model.layers[0].attention.query,
                decoder.model.layers[0].attention.key,
                decoder.model.layers[0].attention.value,
            ]) != nil)
        }
        eval(decoder.parameters())  // as production does before the first step
        let hidden = MLXRandom.normal([1, 64], key: MLXRandom.key(2)).asType(.bfloat16)
        let tokens: [Int32] = [5, 2, 7, 11]

        let cache = decoder.model.makeCache()
        decoder.startFrame(backboneHiddenState: hidden, cache: cache)
        var state = decoder.startFrame(backboneHiddenState: hidden)
        for head in 0..<tokens.count {
            let cached = decoder.stepLogits(cache: cache, headIndex: head, tokenID: MLXArray([tokens[head]]))
            let compiled = decoder.stepLogits(state: &state, tokenID: MLXArray([tokens[head]]))
            #expect(compiled.shape == [1, 16])
            #expect(arrayEqual(cached, compiled).item(Bool.self), "head \(head)")
            let cachedState = cache.flatMap { $0.state }
            #expect(cachedState.count == state.count)
            for (cachedArray, compiledArray) in zip(cachedState, state) {
                #expect(arrayEqual(cachedArray, compiledArray).item(Bool.self), "keys and values, head \(head)")
            }
        }
    }

    @Test func promptUsesVoiceAsInstruction() {
        #expect(BreezeTTSModel.promptText(text: "Hello", instruction: nil) == "[S0]Hello")
        #expect(
            BreezeTTSModel.promptText(text: "Hello", instruction: "Warm and calm")
                == "[S0]<ins_bos>Warm and calm<ins_eos>Hello"
        )
    }

    @Test func guidanceNeedsAnInstructionAndANonUnitScale() {
        #expect(BreezeTTSModel.usesGuidance(instruction: "Warm and calm", cfgScale: 4))
        #expect(BreezeTTSModel.usesGuidance(instruction: "Warm and calm", cfgScale: 2.5))
        #expect(!BreezeTTSModel.usesGuidance(instruction: "Warm and calm", cfgScale: 1))
        #expect(!BreezeTTSModel.usesGuidance(instruction: nil, cfgScale: 4))
        #expect(!BreezeTTSModel.usesGuidance(instruction: "", cfgScale: 4))
    }

    @Test func cfgScaleDefaultsToFourAndRejectsNonFiniteValues() throws {
        let model = try makeTinyBreezeModel()
        #expect(model.cfgScale == 4)
        func expectRejected(_ cfgScale: Float?) {
            do {
                _ = try makeTinyGenerator(model, promptKey: 1, instruction: "Warm", cfgScale: cfgScale, seed: 1, maxFrames: 1)
                Issue.record("A non-finite cfgScale should be rejected")
            } catch AudioGenerationError.invalidInput(let message) {
                #expect(message.contains("cfgScale"))
            } catch {
                Issue.record("Unexpected error \(error)")
            }
        }
        expectRejected(.nan)
        expectRejected(.infinity)
        model.cfgScale = .nan
        expectRejected(nil)
    }

    @Test func generatorStepsOneFrameAtATimeUpToItsLimit() throws {
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        let generator = try makeTinyGenerator(model, promptKey: 1, instruction: nil, seed: 7, maxFrames: 3)
        for count in 1...3 {
            #expect(!generator.isFinished)
            #expect(generator.finishReason == nil)
            #expect(!generator.hasReleasedState)
            let frame = try #require(generator.step())
            #expect(frame.count == 4)
            #expect(generator.frames.count == count)
            #expect(generator.frames.last == frame)
            // Codec tokens only: no reserved IDs and no end-of-speech.
            #expect(frame.allSatisfy { $0 >= 0 && $0 < 16 })
        }
        #expect(generator.isFinished)
        #expect(generator.finishReason == .maxFrames)
        #expect(generator.hasReleasedState)
        #expect(generator.step() == nil)
        #expect(generator.frames.count == 3)
        #expect(generator.finishReason == .maxFrames)
    }

    @Test func generatorReportsEndOfSpeechAndReleasesItsState() throws {
        let model = try makeTinyBreezeModel()
        // A zero final norm makes every first-codebook logit zero, so with
        // top-k off each step samples end-of-speech with probability 1/17
        // (16 codec tokens plus end-of-speech). (Top-k would be capped at the
        // 16 codec tokens and, on this tie, could drop end-of-speech.) With a
        // fixed seed the outcome is fixed; this one ends before the limit.
        try model.update(parameters: ModuleParameters.unflattened([
            ("backbone_model.norm.weight", MLXArray.zeros([8]))
        ]))
        let generator = try makeTinyGenerator(
            model, promptKey: 1, instruction: nil, seed: 1, maxFrames: 500, topK: 0
        )
        let frames = runToEnd(generator)
        #expect(frames.count < 500)
        #expect(generator.finishReason == .endOfSpeech)
        #expect(generator.hasReleasedState)
        #expect(generator.step() == nil)
        #expect(generator.frames == frames)
        #expect(generator.finishReason == .endOfSpeech)
    }

    @Test func guidanceScaleChangesFramesAndScaleOneSkipsTheUnconditionalPrompt() throws {
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        #expect(model.cfgScale == 4)
        func requestedPrompts(cfgScale: Float?, instruction: String?) throws -> [String?] {
            var requested = [String?]()
            _ = try model.makeGenerator(
                instruction: instruction,
                parameters: GenerateParameters(maxTokens: 1, temperature: 0.9, seed: 1),
                cfgScale: cfgScale
            ) {
                requested.append($0)
                return tinyPrompt($0, key: 1)
            }
            return requested
        }
        #expect(try requestedPrompts(cfgScale: nil, instruction: "Warm") == ["Warm", nil])
        #expect(try requestedPrompts(cfgScale: 2, instruction: "Warm") == ["Warm", nil])
        #expect(try requestedPrompts(cfgScale: 1, instruction: "Warm") == ["Warm"])
        #expect(try requestedPrompts(cfgScale: 4, instruction: nil) == [nil])

        // The model's default stays 4; only the argument differs.
        let guided = runToEnd(try makeTinyGenerator(model, promptKey: 1, instruction: "Warm", cfgScale: 4, seed: 3, maxFrames: 10))
        let unguided = runToEnd(try makeTinyGenerator(model, promptKey: 1, instruction: "Warm", cfgScale: 1, seed: 3, maxFrames: 10))
        #expect(guided.count == 10)
        #expect(unguided.count == 10)
        #expect(guided != unguided)
    }

    @Test func generatorsKeepTheScaleTheyWereMadeWith() throws {
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        // Each generator takes the model's scale when it is made and is
        // stepped while the model's scale is still that value.
        model.cfgScale = 4
        let soloFour = runToEnd(try makeTinyGenerator(model, promptKey: 1, instruction: "Warm", seed: 1, maxFrames: 10))
        model.cfgScale = 2
        let soloTwo = runToEnd(try makeTinyGenerator(model, promptKey: 1, instruction: "Warm", seed: 1, maxFrames: 10))
        #expect(soloFour != soloTwo)

        // Now the model's scale changes after both are made, before stepping.
        model.cfgScale = 4
        let four = try makeTinyGenerator(model, promptKey: 1, instruction: "Warm", seed: 1, maxFrames: 10)
        model.cfgScale = 2
        let two = try makeTinyGenerator(model, promptKey: 1, instruction: "Warm", seed: 1, maxFrames: 10)
        model.cfgScale = 7
        while !four.isFinished || !two.isFinished {
            four.step()
            two.step()
        }
        #expect(four.frames == soloFour)
        #expect(two.frames == soloTwo)
    }

    @Test func framesDependOnEarlierFrames() throws {
        // With greedy sampling, a step depends only on the backbone state. If
        // a generator did not feed each frame back into the backbone, that
        // state would never change and every frame would repeat the first.
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        let frames = runToEnd(try makeTinyGenerator(
            model, promptKey: 1, instruction: nil, seed: 1, maxFrames: 12, temperature: 0
        ))
        #expect(frames.count == 12)
        #expect(Set(frames).count > 1)
    }

    @Test func seededGeneratorsSteppedAlternatelyMatchSoloRuns() throws {
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        let soloGuided = runToEnd(try makeTinyGenerator(model, promptKey: 1, instruction: "Warm", seed: 1, maxFrames: 12))
        let soloPlain = runToEnd(try makeTinyGenerator(model, promptKey: 2, instruction: nil, seed: 2, maxFrames: 9))
        #expect(soloGuided.count == 12)
        #expect(soloPlain.count == 9)

        let guided = try makeTinyGenerator(model, promptKey: 1, instruction: "Warm", seed: 1, maxFrames: 12)
        let plain = try makeTinyGenerator(model, promptKey: 2, instruction: nil, seed: 2, maxFrames: 9)
        while !guided.isFinished || !plain.isFinished {
            guided.step()
            plain.step()
        }
        #expect(guided.frames == soloGuided)
        #expect(plain.frames == soloPlain)
    }

    @Test func generatorSamplingDependsOnItsSeed() throws {
        // Guards the interleaving test against a model that samples
        // deterministically, which would pass it trivially.
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        let first = runToEnd(try makeTinyGenerator(model, promptKey: 1, instruction: nil, seed: 1, maxFrames: 8))
        let again = runToEnd(try makeTinyGenerator(model, promptKey: 1, instruction: nil, seed: 1, maxFrames: 8))
        let other = runToEnd(try makeTinyGenerator(model, promptKey: 1, instruction: nil, seed: 2, maxFrames: 8))
        #expect(first == again)
        #expect(first != other)
    }

    @Test func repetitionPenaltyCoversTheWholeHistoryOncePerToken() throws {
        // Matches the Python reference's `_apply_repetition_penalty`: every
        // distinct token in the history is penalized once, however long ago
        // or however often it occurred, and the rest are untouched.
        let model = try makeTinyBreezeModel()
        let logits = MLXArray([4, -4, 2, 1, 0.5] as [Float]).reshaped([1, 5])
        // Token 0 occurs 31 steps back, beyond the default context of 20;
        // token 1 repeats; 9 is out of range and is skipped.
        let history = [0] + Array(repeating: 1, count: 29) + [2, 9]
        let penalized = model.applyRepetitionPenalty(logits, generatedTokens: history, penalty: 2)
            .asArray(Float.self)
        #expect(penalized == [2, -8, 1, 1, 0.5])
        #expect(model.applyRepetitionPenalty(logits, generatedTokens: history, penalty: 1)
            .asArray(Float.self) == [4, -4, 2, 1, 0.5])
    }

    @Test func repetitionContextSizeDoesNotChangeFrames() throws {
        // Breeze, like the Python reference, has no penalty window. The
        // penalty itself must change the frames, or the comparison of
        // context sizes below would pass trivially.
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        func frames(penalty: Float, contextSize: Int) throws -> [[Int32]] {
            runToEnd(try model.makeGenerator(
                instruction: nil,
                parameters: GenerateParameters(
                    maxTokens: 30, temperature: 0, repetitionPenalty: penalty,
                    repetitionContextSize: contextSize, seed: 1
                ),
                cfgScale: 1
            ) { tinyPrompt($0, key: 1) })
        }
        let unpenalized = try frames(penalty: 1, contextSize: 20)
        let windowOne = try frames(penalty: 4, contextSize: 1)
        #expect(windowOne != unpenalized)
        #expect(try frames(penalty: 4, contextSize: 20) == windowOne)
        #expect(try frames(penalty: 4, contextSize: 1000) == windowOne)
    }

    /// A stand-in for a voice-cloning prefix: embeddings that every
    /// prompt of one reference starts with.
    static func tinyPrefix(key: UInt64 = 50) -> MLXArray {
        MLXRandom.normal([1, 6, 8], key: MLXRandom.key(key))
    }

    static func tinyPrepared(_ model: BreezeTTSModel, key: UInt64 = 50) -> BreezePreparedPrompt {
        model.preparePrompt(prefix: tinyPrefix(key: key), codes: MLXArray.zeros([1, 3, 4], dtype: .int32))
    }

    /// A generator whose prompt is ``tinyPrefix`` then ``tinyPrompt``, made
    /// either in one prefill or from a prepared prefix.
    static func tinyClone(
        _ model: BreezeTTSModel,
        prepared: BreezePreparedPrompt?,
        instruction: String?,
        cfgScale: Float,
        seed: UInt64,
        maxFrames: Int
    ) throws -> BreezeGenerator {
        let parameters = GenerateParameters(maxTokens: maxFrames, temperature: 0.9, topP: 1, topK: 50, seed: seed)
        if let prepared {
            return try model.makeGenerator(
                instruction: instruction, prepared: prepared, parameters: parameters, cfgScale: cfgScale
            ) { tinyPrompt($0, key: 1) }
        }
        return try model.makeGenerator(instruction: instruction, parameters: parameters, cfgScale: cfgScale) {
            concatenated([tinyPrefix(), tinyPrompt($0, key: 1)], axis: 1)
        }
    }

    /// In float32, as here, prefilling the prefix and then the target gives
    /// the same frames as one prefill; in bfloat16 it need not (see the
    /// real-model test).
    @Test func preparedPromptGivesTheSameFramesAsOnePrefill() throws {
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        let prepared = Self.tinyPrepared(model)
        #expect(prepared.tokenCount == 6)
        for (instruction, cfgScale) in [(nil, 1), ("Warm", 1), ("Warm", 4)] as [(String?, Float)] {
            let whole = try Self.tinyClone(
                model, prepared: nil, instruction: instruction, cfgScale: cfgScale, seed: 3, maxFrames: 20
            )
            let split = try Self.tinyClone(
                model, prepared: prepared, instruction: instruction, cfgScale: cfgScale, seed: 3, maxFrames: 20
            )
            #expect(split.promptTokenCount == whole.promptTokenCount)
            let frames = runToEnd(whole)
            #expect(frames.count == 20)
            #expect(runToEnd(split) == frames, "instruction \(instruction ?? "nil"), cfgScale \(cfgScale)")
        }
        // The prefix matters, or the comparison above would pass trivially.
        let otherPrefix = Self.tinyPrepared(model, key: 51)
        #expect(
            runToEnd(try Self.tinyClone(model, prepared: otherPrefix, instruction: nil, cfgScale: 1, seed: 3, maxFrames: 20))
                != runToEnd(try Self.tinyClone(model, prepared: prepared, instruction: nil, cfgScale: 1, seed: 3, maxFrames: 20))
        )
    }

    @Test func generatorsSharingAPreparedPromptDoNotChangeIt() throws {
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        let prepared = Self.tinyPrepared(model)
        // The whole prepared arrays, not only what a cache would read.
        #expect(prepared.keyValueArrays.allSatisfy { $0.dim(2) == prepared.tokenCount })
        let before = prepared.keyValueArrays.map { $0.asArray(Float.self) }
        let bytes = prepared.byteCount
        let soloGuided = runToEnd(try Self.tinyClone(model, prepared: prepared, instruction: "Warm", cfgScale: 4, seed: 1, maxFrames: 12))
        let soloPlain = runToEnd(try Self.tinyClone(model, prepared: prepared, instruction: nil, cfgScale: 1, seed: 2, maxFrames: 9))

        let guided = try Self.tinyClone(model, prepared: prepared, instruction: "Warm", cfgScale: 4, seed: 1, maxFrames: 12)
        let plain = try Self.tinyClone(model, prepared: prepared, instruction: nil, cfgScale: 1, seed: 2, maxFrames: 9)
        while !guided.isFinished || !plain.isFinished {
            guided.step()
            plain.step()
        }
        #expect(guided.frames == soloGuided)
        #expect(plain.frames == soloPlain)
        #expect(prepared.keyValueArrays.map { $0.asArray(Float.self) } == before)
        #expect(prepared.makeCache().allSatisfy { $0.offset == 6 })
        #expect(prepared.byteCount == bytes)

        // A cache trimmed and overwritten in place still leaves them alone.
        for cache in prepared.makeCache() {
            cache.trim(3)
            _ = cache.update(keys: MLXArray.ones([1, 1, 2, 4]), values: MLXArray.ones([1, 1, 2, 4]))
            eval(cache.state)
        }
        #expect(prepared.keyValueArrays.map { $0.asArray(Float.self) } == before)
        // Two layers of keys and values, [1, 1, 6, 4] float32 each, plus the codes.
        #expect(bytes == 2 * 2 * 6 * 4 * 4 + 3 * 4 * 4)
    }

    /// Records what the stand-in prompt encoders are asked to encode.
    final class TinyEncoderLog {
        var texts = [String]()
        var audioCalls = 0
    }

    /// Reference codes for the tiny model: three frames of codec tokens,
    /// none of them the codebook end-of-speech token (0).
    static var tinyCodes: MLXArray { MLXArray((1...12).map(Int32.init)).reshaped([1, 3, 4]) }

    /// Prompt encoders standing in for the tokenizers: one ID per UTF-8 byte,
    /// below the text encoder's end-of-image index (31).
    static func tinyEncoders(_ log: TinyEncoderLog) -> BreezePromptEncoders {
        BreezePromptEncoders(
            text: { text in
                log.texts.append(text)
                return text.utf8.map { Int($0) % 31 }
            },
            audio: { _ in
                log.audioCalls += 1
                return tinyCodes
            }
        )
    }

    static func allEqual(_ a: MLXArray, _ b: MLXArray) -> Bool {
        a.shape == b.shape && (a .== b).all().item(Bool.self)
    }

    /// The voice-cloning prompt is the reference transcript, the reference
    /// codes and an all-EOS frame, then the target segment with the
    /// instruction, and the uncached path lays it out as the cached one does.
    @Test func voiceCloningPromptLayout() throws {
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        let log = TinyEncoderLog()
        let encoders = Self.tinyEncoders(log)
        let ids = { (text: String) in text.utf8.map { Int($0) % 31 } }

        let prepared = try model.preparePrompt(refAudio: MLXArray.zeros([2400]), refText: "ref words", encoders: encoders)
        #expect(log.texts == ["[S0]ref words"])
        #expect(log.audioCalls == 1)
        let refIDs = ids("[S0]ref words")
        #expect(prepared.tokenCount == refIDs.count + 3 + 1)
        #expect(Self.allEqual(prepared.referenceCodes, Self.tinyCodes))

        let prefix = try model.referencePrefixEmbeddings(codes: Self.tinyCodes, refText: "ref words", encoders: encoders)
        let textEnd = refIDs.count
        #expect(prefix.dim(1) == prepared.tokenCount)
        #expect(Self.allEqual(prefix[0..., ..<textEnd, 0...], model.textEmbeddings(ids: refIDs)))
        #expect(Self.allEqual(prefix[0..., textEnd ..< textEnd + 3, 0...], model.backboneModel.embedTokens(Self.tinyCodes)))
        let eosFrame = MLXArray([Int32](repeating: Int32(model.config.codebookEOSTokenID), count: 4)).reshaped([1, 1, 4])
        #expect(Self.allEqual(prefix[0..., (prefix.dim(1) - 1)..., 0...], model.backboneModel.embedTokens(eosFrame)))

        // The same generation three ways: uncached, cached, and from the
        // whole prompt spelled out here and prefilled at once (in float32,
        // as here, one prefill and a split prefill agree).
        let settings = GenerateParameters(maxTokens: 15, temperature: 0.9, topP: 1, topK: 50, seed: 4)
        log.texts = []
        let uncached = runToEnd(try model.makeGenerator(
            text: "Hello", instruction: "Warm", refAudio: MLXArray.zeros([2400]), refText: "ref words",
            parameters: settings, cfgScale: 4, encoders: encoders
        ))
        #expect(log.texts == ["[S0]ref words", "[S0]<ins_bos>Warm<ins_eos>Hello", "[S0]Hello"])
        log.texts = []
        let cached = runToEnd(try model.makeGenerator(
            text: "Hello", instruction: "Warm", prepared: prepared, parameters: settings, cfgScale: 4, encoders: encoders
        ))
        #expect(log.texts == ["[S0]<ins_bos>Warm<ins_eos>Hello", "[S0]Hello"])
        let spelledOut = runToEnd(try model.makeGenerator(instruction: "Warm", parameters: settings, cfgScale: 4) { instruction in
            concatenated([
                model.textEmbeddings(ids: refIDs),
                model.backboneModel.embedTokens(Self.tinyCodes),
                model.backboneModel.embedTokens(eosFrame),
                model.textEmbeddings(ids: ids(instruction.map { "[S0]<ins_bos>\($0)<ins_eos>Hello" } ?? "[S0]Hello")),
            ], axis: 1)
        })
        #expect(uncached.count == 15)
        #expect(uncached == spelledOut)
        #expect(cached == spelledOut)
    }

    @Test func badSettingsFailBeforeTheReferenceIsEncoded() throws {
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        for (cfgScale, maxTokens, message) in [(Float.nan, 10, "cfgScale"), (1, 0, "maxTokens")] {
            let log = TinyEncoderLog()
            do {
                _ = try model.makeGenerator(
                    text: "Hello", instruction: nil, refAudio: MLXArray.zeros([2400]), refText: "ref words",
                    parameters: GenerateParameters(maxTokens: maxTokens, temperature: 0.9, seed: 1),
                    cfgScale: cfgScale, encoders: Self.tinyEncoders(log)
                )
                Issue.record("Bad \(message) should be rejected")
            } catch AudioGenerationError.invalidInput(let reason) {
                #expect(reason.contains(message))
            }
            #expect(log.audioCalls == 0)
            #expect(log.texts.isEmpty)
        }
    }

    @Test func aPreparedPromptOnlyWorksWithItsOwnModel() throws {
        let model = try makeTinyBreezeModelWithoutEarlyEOS()
        let prepared = Self.tinyPrepared(try makeTinyBreezeModelWithoutEarlyEOS())
        #expect(throws: AudioGenerationError.self) {
            _ = try Self.tinyClone(model, prepared: prepared, instruction: nil, cfgScale: 1, seed: 1, maxFrames: 1)
        }
        // The public entry points need the tokenizers.
        #expect(throws: AudioGenerationError.self) {
            _ = try model.preparePrompt(refAudio: MLXArray.zeros([2400]), refText: "Hello")
        }
        #expect(throws: AudioGenerationError.self) {
            _ = try model.makeGenerator(text: "Hello", prepared: Self.tinyPrepared(model))
        }
    }

    @Test func sanitizeSeparatesMainModelFromCodecWeights() {
        let depth = MLXArray.ones([2, 2])
        let stale = MLXArray.zeros([2, 2])
        let sanitized = BreezeTTSModel.sanitize(weights: [
            "depth_decoder.model.embed_tokens.weight": depth,
            "backbone_model.embed_tokens.embed_audio_tokens.weight": stale,
            "codec_model.decoder.weight": MLXArray.ones([1]),
            "backbone_model.rotary_emb.inv_freq": MLXArray.ones([1]),
        ])
        #expect(sanitized["codec_model.decoder.weight"] == nil)
        #expect(sanitized["backbone_model.rotary_emb.inv_freq"] == nil)
        #expect(
            sanitized["backbone_model.embed_tokens.embed_audio_tokens.weight"]?.shape
                == depth.shape
        )
    }
}


/// A tiny Breeze model with a randomly initialized codec decoder: four
/// codebooks of 16 codes, 24 samples per frame, and an 8-frame attention
/// window, so short frame lists already exercise the rotating KV cache.
private func makeTinyBreezeModelWithCodec(slidingWindow: Int = 8) throws -> BreezeTTSModel {
    let model = try makeTinyBreezeModel()
    let json = """
    {
      "decode_upsample_rate": 24,
      "decoder_config": {
        "latent_dim": 16, "codebook_dim": 8, "codebook_size": 16, "decoder_dim": 32,
        "hidden_size": 16, "intermediate_size": 32, "head_dim": 8,
        "num_attention_heads": 2, "num_key_value_heads": 2, "num_hidden_layers": 2,
        "num_quantizers": 4, "num_semantic_quantizers": 1, "sliding_window": \(slidingWindow),
        "upsample_rates": [2, 3], "upsampling_ratios": [2, 2]
      }
    }
    """
    let config = try JSONDecoder().decode(Qwen3TTSTokenizerConfig.self, from: Data(json.utf8))
    let tokenizer = Qwen3TTSSpeechTokenizer(config: config)
    // Every weight random, with matrices scaled by their fan-in so that the
    // signal neither vanishes nor saturates through the layers.
    let parameters = tokenizer.parameters().flattened().enumerated().map { index, entry in
        let (key, value) = entry
        let name = key.split(separator: ".").last.map(String.init) ?? key
        if name.hasPrefix("_") {
            return (key, value)
        }
        if name == "cluster_usage" {
            return (key, MLXArray.ones(value.shape))
        }
        let noise = MLXRandom.normal(value.shape, key: MLXRandom.key(UInt64(1000 + index)))
        if name == "embedding_sum" {
            return (key, noise)
        }
        if value.ndim == 1 {
            return (key, key.hasSuffix("norm.weight") ? 1 + 0.1 * noise : 0.1 * noise)
        }
        let fanIn = value.shape.dropFirst().reduce(1, *)
        // The output convolution is quieter, to keep clear of the clip.
        let gain: Float = key.hasPrefix("decoder.decoder.4.") ? 0.05 : 1
        return (key, gain * noise / Float(fanIn).squareRoot())
    }
    try tokenizer.update(parameters: ModuleParameters.unflattened(parameters), verify: .all)
    eval(tokenizer.parameters())
    model.audioTokenizer = tokenizer
    return model
}

private func randomBreezeFrames(_ count: Int, key: UInt64) -> [[Int32]] {
    let codes = MLXRandom.randInt(low: 0, high: 16, [count, 4], key: MLXRandom.key(key))
        .asType(.int32).asArray(Int32.self)
    return (0..<count).map { Array(codes[($0 * 4)..<($0 * 4 + 4)]) }
}

/// Streams `frames` through a new decoder, appending `cadence` frames at a
/// time, and returns everything the decoder returned, in order.
private func streamDecode(
    _ model: BreezeTTSModel,
    _ frames: [[Int32]],
    chunkFrames: Int,
    cadence: Int
) throws -> [Float] {
    let decoder = try model.makeStreamingDecoder(chunkFrames: chunkFrames)
    var samples = [Float]()
    for start in stride(from: 0, to: frames.count, by: cadence) {
        let batch = Array(frames[start..<min(start + cadence, frames.count)])
        samples += try decoder.append(frames: batch).asArray(Float.self)
    }
    samples += try decoder.finish().asArray(Float.self)
    return samples
}

/// Largest absolute difference, and signal-to-noise ratio in decibels with
/// `reference` as the signal and the difference as the noise.
private func comparison(_ samples: [Float], _ reference: [Float]) -> (maxDifference: Float, snr: Double) {
    var maxDifference: Float = 0
    var signal = 0.0
    var noise = 0.0
    for (sample, expected) in zip(samples, reference) {
        maxDifference = max(maxDifference, abs(sample - expected))
        signal += Double(expected) * Double(expected)
        noise += Double(sample - expected) * Double(sample - expected)
    }
    return (maxDifference, noise == 0 ? .infinity : 10 * log10(signal / noise))
}

@Suite("BreezeTTS streaming decode")
struct BreezeStreamingDecodeTests {
    /// Decoding a frame list in pieces rounds differently from decoding it in
    /// one pass. The largest differences measured were 8.5e-7 on this tiny
    /// codec and 5.8e-6 (SNR 121 dB) on the real Breeze codec, so this allows
    /// more than ten times that while staying far below anything audible:
    /// 1e-4 of full scale is -80 dBFS.
    static let tolerance: Float = 1e-4

    @Test func decodedOutputDependsOnTheCodesAndIsNotClipped() throws {
        // Guards the comparisons below against a codec that ignores its input
        // or saturates.
        let model = try makeTinyBreezeModelWithCodec()
        let first = try model.decode(frames: randomBreezeFrames(20, key: 1)).asArray(Float.self)
        let second = try model.decode(frames: randomBreezeFrames(20, key: 2)).asArray(Float.self)
        #expect(first.count == 20 * 24)
        #expect(first.allSatisfy { $0.isFinite && abs($0) < 0.99 })
        #expect(first.contains { abs($0) > 1e-3 })
        #expect(comparison(first, second).maxDifference > 1e-2)
        // 20 frames span more than the 8-frame attention window, so a wider
        // window changes the output: the transformer's context matters.
        let wider = try makeTinyBreezeModelWithCodec(slidingWindow: 64)
            .decode(frames: randomBreezeFrames(20, key: 1)).asArray(Float.self)
        #expect(comparison(first, wider).maxDifference > 1e-3)
    }

    @Test func outputIsTheSameForEveryAppendCadence() throws {
        let model = try makeTinyBreezeModelWithCodec()
        let frames = randomBreezeFrames(40, key: 3)
        for chunkFrames in [1, 3] {
            let everyFrame = try streamDecode(model, frames, chunkFrames: chunkFrames, cadence: 1)
            #expect(everyFrame.count == 40 * 24)
            for cadence in [2, 5, 7, 40] {
                let other = try streamDecode(model, frames, chunkFrames: chunkFrames, cadence: cadence)
                #expect(other == everyFrame, "chunkFrames \(chunkFrames), cadence \(cadence)")
            }
        }
    }

    @Test(arguments: [1, 4, 7])
    func interleavedStreamsMatchSoloStreams(chunkFrames: Int) throws {
        let model = try makeTinyBreezeModelWithCodec()
        let firstFrames = randomBreezeFrames(23, key: 4)
        let secondFrames = randomBreezeFrames(17, key: 5)
        let soloFirst = try streamDecode(model, firstFrames, chunkFrames: chunkFrames, cadence: 1)
        let soloSecond = try streamDecode(model, secondFrames, chunkFrames: chunkFrames, cadence: 1)

        let first = try model.makeStreamingDecoder(chunkFrames: chunkFrames)
        let second = try model.makeStreamingDecoder(chunkFrames: chunkFrames)
        var firstSamples = [Float]()
        var secondSamples = [Float]()
        for index in 0..<max(firstFrames.count, secondFrames.count) {
            if index < firstFrames.count {
                firstSamples += try first.append(frames: [firstFrames[index]]).asArray(Float.self)
            }
            if index < secondFrames.count {
                secondSamples += try second.append(frames: [secondFrames[index]]).asArray(Float.self)
            }
        }
        firstSamples += try first.finish().asArray(Float.self)
        secondSamples += try second.finish().asArray(Float.self)
        #expect(firstSamples == soloFirst)
        #expect(secondSamples == soloSecond)
        #expect(soloFirst.count == 23 * 24)
        #expect(soloSecond.count == 17 * 24)
    }

    @Test func wholeDecodesBetweenAppendsLeaveAStreamUnchanged() throws {
        let model = try makeTinyBreezeModelWithCodec()
        let frames = randomBreezeFrames(23, key: 10)
        let other = randomBreezeFrames(11, key: 11)
        let solo = try streamDecode(model, frames, chunkFrames: 3, cadence: 1)
        let soloWhole = try model.decode(frames: other).asArray(Float.self)

        let decoder = try model.makeStreamingDecoder(chunkFrames: 3)
        var samples = [Float]()
        for frame in frames {
            samples += try decoder.append(frames: [frame]).asArray(Float.self)
            #expect(try model.decode(frames: other).asArray(Float.self) == soloWhole)
        }
        samples += try decoder.finish().asArray(Float.self)
        #expect(samples == solo)
    }

    @Test func streamedOutputMatchesWholeDecodeWithinTolerance() throws {
        let model = try makeTinyBreezeModelWithCodec()
        // 40 frames is five attention windows, so the rotating KV cache wraps.
        let frames = randomBreezeFrames(40, key: 6)
        let whole = try model.decode(frames: frames).asArray(Float.self)
        for chunkFrames in [1, 2, 5, 40] {
            let streamed = try streamDecode(model, frames, chunkFrames: chunkFrames, cadence: 1)
            #expect(streamed.count == whole.count)
            let result = comparison(streamed, whole)
            print("Breeze tiny codec, chunkFrames \(chunkFrames): max |streamed - whole| = \(result.maxDifference), SNR = \(result.snr) dB")
            #expect(result.maxDifference < Self.tolerance, "chunkFrames \(chunkFrames)")
        }
    }

    @Test func firstSamplesArriveAfterOneChunk() throws {
        let model = try makeTinyBreezeModelWithCodec()
        let frames = randomBreezeFrames(10, key: 7)
        for chunkFrames in [1, 4] {
            let decoder = try model.makeStreamingDecoder(chunkFrames: chunkFrames)
            #expect(decoder.samplesPerFrame == 24)
            var counts = [Int]()
            for frame in frames {
                counts.append(try decoder.append(frames: [frame]).size)
            }
            let tail = try decoder.finish().size
            let expected = (1...10).map { $0 % chunkFrames == 0 ? chunkFrames * 24 : 0 }
            #expect(counts == expected, "chunkFrames \(chunkFrames)")
            #expect(tail == (10 % chunkFrames) * 24)
            #expect(decoder.decodedFrameCount == 10)
        }
    }

    @Test func finishReleasesTheStateAndEndsTheStream() throws {
        let model = try makeTinyBreezeModelWithCodec()
        let decoder = try model.makeStreamingDecoder(chunkFrames: 4)
        _ = try decoder.append(frames: randomBreezeFrames(6, key: 8))
        #expect(!decoder.hasReleasedState)
        #expect(decoder.appendedFrameCount == 6)
        #expect(decoder.decodedFrameCount == 4)
        #expect(try decoder.finish().size == 2 * 24)
        #expect(decoder.isFinished)
        #expect(decoder.hasReleasedState)
        #expect(decoder.decodedFrameCount == 6)
        #expect(try decoder.finish().size == 0)
        #expect(throws: AudioGenerationError.self) {
            _ = try decoder.append(frames: randomBreezeFrames(1, key: 9))
        }
    }

    @Test func rejectsMalformedFramesAndChunkSizes() throws {
        let model = try makeTinyBreezeModelWithCodec()
        #expect(throws: AudioGenerationError.self) { _ = try model.makeStreamingDecoder(chunkFrames: 0) }
        let decoder = try model.makeStreamingDecoder()
        #expect(throws: AudioGenerationError.self) { _ = try decoder.append(frames: [[1, 2, 3]]) }
        // Codes outside 0..<16, the tiny codec's codebook size, in any codebook.
        for bad: [Int32] in [[-1, 0, 0, 0], [0, 0, 16, 0], [0, 0, 0, Int32.max]] {
            #expect(throws: AudioGenerationError.self) {
                _ = try decoder.append(frames: [[1, 2, 3, 4], bad])
            }
        }
        #expect(decoder.appendedFrameCount == 0)
        // A rejected call keeps none of its frames.
        #expect(try decoder.append(frames: randomBreezeFrames(4, key: 12)).size == 4 * 24)
        #expect(throws: AudioGenerationError.self) { _ = try makeTinyBreezeModel().makeStreamingDecoder() }
    }

    @Test func generateStreamRejectsIntervalsThatAreNotPositiveAndFinite() async throws {
        // A finite interval too large to convert to a frame count used to trap.
        let model = try makeTinyBreezeModelWithCodec()
        for interval in [0, -1, .nan, .infinity, 1e300] as [Double] {
            do {
                for try await _ in model.generateStream(
                    text: "Hello", voice: nil, refAudio: nil, refText: nil, language: nil,
                    generationParameters: model.defaultGenerationParameters,
                    streamingInterval: interval
                ) {}
                Issue.record("streamingInterval \(interval) should be rejected")
            } catch AudioGenerationError.invalidInput(let message) {
                #expect(message.contains("streamingInterval"))
            }
        }
    }
}

/// The Breeze checkpoint for the real-model tests, from `BREEZE_MODEL_DIR`.
/// Through xcodebuild, set `TEST_RUNNER_BREEZE_MODEL_DIR`.
private let breezeModelDirectory = ProcessInfo.processInfo.environment["BREEZE_MODEL_DIR"]

/// Loaded once and shared by the real-model tests, on the thread they run on.
private let breezeRealModel = Task<BreezeTTSModel, Error> {
    try await onMLXTestThread {
        try await BreezeTTSModel.fromModelDirectory(URL(fileURLWithPath: breezeModelDirectory ?? ""))
    }
}

/// Its recorded codes are exact, so it runs on its own thread (``MLXThreadTrait``).
@Suite("BreezeTTS real model", .serialized, .mlxThread, .enabled(if: breezeModelDirectory != nil))
struct BreezeTTSRealModelTests {
    static let referenceText = "Tell me, do you always surrender this easily, or is it just because you want to?"
    static let text = "The harbor was quiet this morning. A light wind came off the water, and the boats rocked gently at their moorings."
    static let instruction = "A warm, slow, low voice"

    /// The voice-cloning clip the recorded codes were made with, from
    /// `BREEZE_REFERENCE_AUDIO`; it speaks ``referenceText``.
    static let referenceAudioPath = ProcessInfo.processInfo.environment["BREEZE_REFERENCE_AUDIO"]

    func parameters(_ model: BreezeTTSModel, seed: UInt64, maxFrames: Int) -> GenerateParameters {
        var parameters = model.defaultGenerationParameters
        parameters.seed = seed
        parameters.maxTokens = maxFrames
        return parameters
    }

    /// The first eight frames generated with seed 42, the default
    /// parameters, ``text``, and the reference clip whose transcript is
    /// ``referenceText``, from mlx-community/Breeze-TTS-2-mlx-8bit on an M1
    /// Max, with the reference prefix and the target prefilled separately
    /// (lark-vm9.5). They were first recorded from a single prefill (fork
    /// commit 467eed9) and re-recorded because the split prefill rounds
    /// differently in bfloat16. Another checkpoint, clip or GPU may
    /// legitimately differ.
    static let recordedClone: [[Int32]] = [
        [730, 1003, 268, 680, 849, 25, 783, 1653, 1673, 2027, 49, 1680, 959, 677, 1669, 2019],
        [1175, 1383, 897, 593, 1604, 1293, 277, 1158, 85, 1784, 1261, 132, 3, 744, 908, 1342],
        [1874, 236, 469, 421, 359, 186, 1305, 1227, 33, 1372, 2030, 35, 904, 1820, 558, 1912],
        [318, 235, 1187, 1388, 1173, 751, 179, 1053, 699, 275, 1864, 1947, 861, 227, 764, 1086],
        [65, 676, 1487, 611, 1770, 1716, 1544, 970, 1468, 1148, 46, 1230, 314, 1297, 964, 1240],
        [65, 1174, 1713, 0, 1157, 160, 762, 1087, 1258, 939, 1945, 516, 945, 1491, 1463, 1523],
        [372, 1597, 149, 859, 1029, 1459, 177, 1126, 653, 1024, 252, 1527, 1569, 1127, 1696, 856],
        [2046, 835, 215, 130, 1736, 73, 930, 1240, 1817, 1916, 982, 539, 528, 1767, 1323, 1673],
    ]
    /// As ``recordedClone``, with ``instruction`` directing the cloned voice
    /// (classifier-free guidance at scale 4).
    static let recordedDirectedClone: [[Int32]] = [
        [1221, 798, 42, 1211, 785, 43, 843, 1648, 1445, 1616, 516, 1452, 635, 662, 1628, 1922],
        [415, 1375, 253, 384, 1952, 677, 313, 795, 490, 1474, 1211, 77, 68, 657, 795, 1431],
        [1164, 362, 604, 315, 274, 13, 1776, 1392, 63, 1239, 2042, 99, 877, 1903, 612, 1966],
        [1175, 305, 1926, 1321, 1288, 925, 253, 949, 711, 41, 1435, 2004, 1028, 54, 1342, 962],
        [318, 1687, 1267, 859, 1499, 1734, 1845, 994, 1136, 1019, 4, 1260, 178, 1406, 783, 1194],
        [65, 698, 1549, 34, 1345, 164, 1287, 970, 926, 1127, 2030, 643, 1190, 1154, 1554, 855],
        [65, 1816, 95, 441, 1012, 1844, 467, 1100, 1141, 939, 521, 1490, 910, 994, 1318, 1267],
        [426, 1009, 215, 809, 1598, 272, 847, 554, 1604, 1784, 1112, 843, 414, 1813, 1166, 1611],
    ]

    @Test(.enabled(if: BreezeTTSRealModelTests.referenceAudioPath != nil))
    func generatorReproducesRecordedCodes() async throws {
        let model = try await breezeRealModel.value
        let reference = try loadAudioArray(
            from: URL(fileURLWithPath: try #require(Self.referenceAudioPath)),
            sampleRate: model.sampleRate
        ).1
        let clone = try model.makeGenerator(
            text: Self.text,
            refAudio: reference,
            refText: Self.referenceText,
            parameters: parameters(model, seed: 42, maxFrames: 8)
        )
        #expect(runToEnd(clone) == Self.recordedClone)

        let directed = try model.makeGenerator(
            text: Self.text,
            instruction: Self.instruction,
            refAudio: reference,
            refText: Self.referenceText,
            parameters: parameters(model, seed: 42, maxFrames: 8)
        )
        #expect(runToEnd(directed) == Self.recordedDirectedClone)
    }

    @Test func generatorsSteppedAlternatelyMatchSoloRuns() async throws {
        let model = try await breezeRealModel.value
        func makePlain() throws -> BreezeGenerator {
            try model.makeGenerator(
                text: Self.text,
                parameters: parameters(model, seed: 1, maxFrames: 12)
            )
        }
        func makeDirected() throws -> BreezeGenerator {
            try model.makeGenerator(
                text: "Good evening. The wind is picking up from the southwest.",
                instruction: Self.instruction,
                parameters: parameters(model, seed: 2, maxFrames: 10)
            )
        }
        let soloPlain = runToEnd(try makePlain())
        let soloDirected = runToEnd(try makeDirected())
        #expect(soloPlain.count == 12)
        #expect(soloDirected.count == 10)

        let plain = try makePlain()
        let directed = try makeDirected()
        while !plain.isFinished || !directed.isFinished {
            plain.step()
            directed.step()
        }
        #expect(plain.frames == soloPlain)
        #expect(directed.frames == soloDirected)
    }

    @Test func generateDecodesTheGeneratorsFrames() async throws {
        let model = try await breezeRealModel.value
        let settings = parameters(model, seed: 5, maxFrames: 6)
        let audio = try await model.generate(
            text: Self.text,
            voice: nil,
            refAudio: nil,
            refText: nil,
            language: nil,
            generationParameters: settings
        )
        let generator = try model.makeGenerator(text: Self.text, parameters: settings)
        let decoded = try model.decode(frames: runToEnd(generator))
        #expect(generator.frames.count == 6)
        #expect(audio.shape == decoded.shape)
        #expect(audio.asArray(Float.self) == decoded.asArray(Float.self))
    }

    /// Breeze ignores `repetitionContextSize`, as the Python reference does:
    /// a whole voice-design utterance at penalty 1.1 is the same with a
    /// context of 20 (the default) or 1. With `BREEZE_REPCTX_SAMPLES_DIR`
    /// set, writes both renders there.
    @Test func repetitionContextSizeDoesNotChangeARealRender() async throws {
        let model = try await breezeRealModel.value
        func render(contextSize: Int) throws -> [[Int32]] {
            var settings = parameters(model, seed: 42, maxFrames: 750)
            settings.repetitionPenalty = 1.1
            settings.repetitionContextSize = contextSize
            return runToEnd(try model.makeGenerator(
                text: Self.text, instruction: Self.instruction, parameters: settings
            ))
        }
        let contextTwenty = try render(contextSize: 20)
        let contextOne = try render(contextSize: 1)
        #expect(contextTwenty.count > 20)
        #expect(contextTwenty == contextOne)

        if let directory = ProcessInfo.processInfo.environment["BREEZE_REPCTX_SAMPLES_DIR"] {
            let url = URL(fileURLWithPath: directory)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            try saveAudioArray(try model.decode(frames: contextTwenty), sampleRate: Double(model.sampleRate),
                               to: url.appendingPathComponent("design-seed42-pen1.1-ctx20.wav"))
            try saveAudioArray(try model.decode(frames: contextOne), sampleRate: Double(model.sampleRate),
                               to: url.appendingPathComponent("design-seed42-pen1.1-ctx1.wav"))
        }
    }

    /// Steps a voice-cloning generation, appending each frame to a streaming
    /// decoder as it is produced, and checks the streamed audio against
    /// `decode(frames:)` of the same frames. With
    /// `BREEZE_STREAMING_SAMPLES_DIR` set, writes both waveforms there.
    @Test(.enabled(if: BreezeTTSRealModelTests.referenceAudioPath != nil))
    func streamedDecodeWhileSteppingMatchesWholeDecode() async throws {
        let model = try await breezeRealModel.value
        let reference = try loadAudioArray(
            from: URL(fileURLWithPath: try #require(Self.referenceAudioPath)),
            sampleRate: model.sampleRate
        ).1
        let generator = try model.makeGenerator(
            text: Self.text,
            refAudio: reference,
            refText: Self.referenceText,
            parameters: parameters(model, seed: 42, maxFrames: 750)
        )
        let decoder = try model.makeStreamingDecoder()
        #expect(decoder.chunkFrames == 4)
        #expect(decoder.samplesPerFrame == 1920)
        var streamed = [Float]()
        var firstAudio: (frames: Int, samples: Int)?
        while let frame = generator.step() {
            let samples = try decoder.append(frames: [frame])
            if firstAudio == nil, samples.size > 0 {
                firstAudio = (generator.frames.count, samples.size)
            }
            streamed += samples.asArray(Float.self)
        }
        streamed += try decoder.finish().asArray(Float.self)
        #expect(decoder.hasReleasedState)

        let frames = generator.frames
        #expect(generator.finishReason == .endOfSpeech)
        // Within the length `decode(frames:)` decodes in one pass.
        #expect(frames.count > 50 && frames.count <= 300)
        #expect(firstAudio?.frames == 4)
        #expect(firstAudio?.samples == 4 * 1920)

        let whole = try model.decode(frames: frames).asArray(Float.self)
        #expect(streamed.count == whole.count)
        let result = comparison(streamed, whole)
        print("Breeze real codec, \(frames.count) frames, chunkFrames 4: max |streamed - whole| = \(result.maxDifference), SNR = \(result.snr) dB, bit-identical: \(streamed == whole)")
        #expect(result.maxDifference < BreezeStreamingDecodeTests.tolerance)

        // Single frames, larger chunks, and two streams of the real codec interleaved.
        let soloSingle = try streamDecode(model, frames, chunkFrames: 1, cadence: 1)
        let single = comparison(soloSingle, whole)
        print("Breeze real codec, \(frames.count) frames, chunkFrames 1: max |streamed - whole| = \(single.maxDifference), SNR = \(single.snr) dB")
        #expect(single.maxDifference < BreezeStreamingDecodeTests.tolerance)
        let soloChunked = try streamDecode(model, frames, chunkFrames: 25, cadence: 1)
        let chunked = comparison(soloChunked, whole)
        print("Breeze real codec, \(frames.count) frames, chunkFrames 25: max |streamed - whole| = \(chunked.maxDifference), SNR = \(chunked.snr) dB")
        #expect(chunked.maxDifference < BreezeStreamingDecodeTests.tolerance)
        let reversed = Array(frames.reversed())
        let soloReversed = try streamDecode(model, reversed, chunkFrames: 4, cadence: 1)
        let forward = try model.makeStreamingDecoder()
        let backward = try model.makeStreamingDecoder()
        var forwardSamples = [Float]()
        var backwardSamples = [Float]()
        for index in frames.indices {
            forwardSamples += try forward.append(frames: [frames[index]]).asArray(Float.self)
            backwardSamples += try backward.append(frames: [reversed[index]]).asArray(Float.self)
        }
        forwardSamples += try forward.finish().asArray(Float.self)
        backwardSamples += try backward.finish().asArray(Float.self)
        #expect(forwardSamples == streamed)
        #expect(backwardSamples == soloReversed)

        if let directory = ProcessInfo.processInfo.environment["BREEZE_STREAMING_SAMPLES_DIR"] {
            let url = URL(fileURLWithPath: directory, isDirectory: true)
            try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
            try saveAudioArray(MLXArray(streamed), sampleRate: Double(model.sampleRate),
                               to: url.appendingPathComponent("clone-seed42-streamed-chunk4.wav"))
            try saveAudioArray(MLXArray(soloChunked), sampleRate: Double(model.sampleRate),
                               to: url.appendingPathComponent("clone-seed42-streamed-chunk25.wav"))
            try saveAudioArray(MLXArray(whole), sampleRate: Double(model.sampleRate),
                               to: url.appendingPathComponent("clone-seed42-whole.wav"))
        }
    }

    @Test func generateStreamWithAnIntervalYieldsChunksOfTheDecodedAudio() async throws {
        let model = try await breezeRealModel.value
        let settings = parameters(model, seed: 5, maxFrames: 12)
        var chunks = [[Float]]()
        var sawInfo = false
        var audioAfterInfo = false
        for try await event in model.generateStream(
            text: Self.text,
            voice: nil,
            refAudio: nil,
            refText: nil,
            language: nil,
            generationParameters: settings,
            streamingInterval: 0.4
        ) {
            switch event {
            case .audio(let audio):
                chunks.append(audio.asArray(Float.self))
                audioAfterInfo = audioAfterInfo || sawInfo
            case .info: sawInfo = true
            default: break
            }
        }
        // 0.4 s is five frames: two chunks while generating, then the rest,
        // all before the info event.
        #expect(sawInfo)
        #expect(!audioAfterInfo)
        #expect(chunks.map(\.count) == [5 * 1920, 5 * 1920, 2 * 1920])

        let generator = try model.makeGenerator(text: Self.text, parameters: settings)
        let whole = try model.decode(frames: runToEnd(generator)).asArray(Float.self)
        let streamed = chunks.flatMap { $0 }
        #expect(streamed.count == whole.count)
        #expect(comparison(streamed, whole).maxDifference < BreezeStreamingDecodeTests.tolerance)
    }

    static let shortLines = ["Stay with me.", "Take a slow breath in, and let it out."]

    func loadReference(_ model: BreezeTTSModel) throws -> MLXArray {
        try loadAudioArray(
            from: URL(fileURLWithPath: try #require(Self.referenceAudioPath)),
            sampleRate: model.sampleRate
        ).1
    }

    /// A prepared reference gives exactly the codes that the same reference
    /// passed directly gives, for whole utterances, with and without an
    /// instruction and guidance. It also prints how far a split prefill's
    /// hidden state is from a single prefill's, the rounding that makes both
    /// paths split.
    @Test(.enabled(if: BreezeTTSRealModelTests.referenceAudioPath != nil))
    func preparedPromptReproducesTheUncachedCodes() async throws {
        let model = try await breezeRealModel.value
        let reference = try loadReference(model)
        let prepared = try model.preparePrompt(refAudio: reference, refText: Self.referenceText)
        let codes = try model.encodeReference(reference)
        #expect(prepared.referenceCodes.shape == codes.shape)
        #expect(prepared.referenceCodes.asArray(Int32.self) == codes.asArray(Int32.self))
        print("Breeze prepared prompt: \(prepared.tokenCount) positions (\(codes.dim(1)) reference frames), \(prepared.byteCount) bytes")

        for text in Self.shortLines + [Self.text] {
            // The backbone's last hidden state after one prefill and after a
            // prefix-then-target prefill.
            let target = try model.targetEmbeddings(text: text, instruction: Self.instruction)
            let whole = model.backboneModel(
                inputEmbeddings: concatenated([
                    try model.referencePrefixEmbeddings(codes: codes, refText: Self.referenceText), target,
                ], axis: 1),
                cache: model.backboneModel.makeCache()
            )[0..., -1, 0...]
            let split = model.backboneModel(inputEmbeddings: target, cache: prepared.makeCache())[0..., -1, 0...]
            let difference = abs(whole - split).max().item(Float.self)
            print("Breeze prepared prompt, \"\(text)\": max |hidden(one prefill) - hidden(prefix, then target)| = \(difference)")

            for (instruction, cfgScale) in [(Self.instruction, 1), (nil, 1), (Self.instruction, 4)] as [(String?, Float)] {
                let settings = parameters(model, seed: 42, maxFrames: 750)
                let uncached = runToEnd(try model.makeGenerator(
                    text: text, instruction: instruction, refAudio: reference, refText: Self.referenceText,
                    parameters: settings, cfgScale: cfgScale
                ))
                let cached = runToEnd(try model.makeGenerator(
                    text: text, instruction: instruction, prepared: prepared,
                    parameters: settings, cfgScale: cfgScale
                ))
                let firstDifference = zip(uncached, cached).enumerated().first { $0.element.0 != $0.element.1 }?.offset
                print("Breeze prepared prompt, \"\(text)\", instruction \(instruction != nil), cfg \(cfgScale): \(uncached.count) frames uncached, \(cached.count) cached, identical: \(uncached == cached), first differing frame: \(firstDifference.map(String.init) ?? "none")")
                #expect(cached == uncached)
            }
        }
        #expect(runToEnd(try model.makeGenerator(
            text: Self.text, prepared: prepared, parameters: parameters(model, seed: 42, maxFrames: 8)
        )) == Self.recordedClone)
        #expect(runToEnd(try model.makeGenerator(
            text: Self.text, instruction: Self.instruction, prepared: prepared,
            parameters: parameters(model, seed: 42, maxFrames: 8)
        )) == Self.recordedDirectedClone)
    }

    /// Generators sharing one prepared prompt, stepped alternately, each
    /// produce their solo codes and leave the prepared keys and values as
    /// they were.
    @Test(.enabled(if: BreezeTTSRealModelTests.referenceAudioPath != nil))
    func generatorsSharingAPreparedPromptMatchSoloRuns() async throws {
        let model = try await breezeRealModel.value
        let prepared = try model.preparePrompt(refAudio: try loadReference(model), refText: Self.referenceText)
        // The whole prepared arrays, not only what a cache would read.
        #expect(prepared.keyValueArrays.allSatisfy { $0.dim(2) == prepared.tokenCount })
        func snapshot() -> [[Float]] {
            prepared.keyValueArrays.map { $0.asType(.float32).asArray(Float.self) }
        }
        let before = snapshot()
        let specs: [(text: String, instruction: String?, cfgScale: Float, seed: UInt64)] = [
            (Self.shortLines[0], Self.instruction, 1, 1),
            (Self.shortLines[1], nil, 1, 2),
            (Self.text, Self.instruction, 4, 3),
        ]
        func make(_ index: Int) throws -> BreezeGenerator {
            let spec = specs[index]
            return try model.makeGenerator(
                text: spec.text, instruction: spec.instruction, prepared: prepared,
                parameters: parameters(model, seed: spec.seed, maxFrames: 40), cfgScale: spec.cfgScale
            )
        }
        let solo = try specs.indices.map { runToEnd(try make($0)) }
        let generators = try specs.indices.map { try make($0) }
        while generators.contains(where: { !$0.isFinished }) {
            for generator in generators { generator.step() }
        }
        for index in specs.indices {
            #expect(solo[index].count > 4)
            #expect(generators[index].frames == solo[index], "generator \(index)")
        }
        #expect(snapshot() == before)
        #expect(prepared.makeCache().allSatisfy { $0.offset == prepared.tokenCount })
    }

    /// Time to first audio for short lines, broken into its parts, with and
    /// without a prepared prompt. Slow; runs only with
    /// `BREEZE_TTFA_BENCHMARK` set. Use a release build.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["BREEZE_TTFA_BENCHMARK"] != nil
                   && BreezeTTSRealModelTests.referenceAudioPath != nil))
    func benchmarkTimeToFirstAudio() async throws {
        let model = try await breezeRealModel.value
        let reference = try loadReference(model)
        let rounds = Int(ProcessInfo.processInfo.environment["BREEZE_BENCHMARK_ROUNDS"] ?? "") ?? 7
        func milliseconds(_ body: () throws -> Void) rethrows -> Double {
            let start = Date()
            try body()
            return Date().timeIntervalSince(start) * 1000
        }
        func median(_ values: [Double]) -> Double { values.sorted()[values.count / 2] }
        func loadAverage() -> String {
            var load = [Double](repeating: 0, count: 3)
            getloadavg(&load, 3)
            return load.map { String(format: "%.2f", $0) }.joined(separator: " ")
        }
        /// Steps four frames and decodes them, as a streaming server does
        /// before it has audio to send; returns (frames ms, decode ms).
        func firstAudio(_ generator: BreezeGenerator) throws -> (Double, Double) {
            let decoder = try model.makeStreamingDecoder(chunkFrames: 4)
            var frames = [[Int32]]()
            let stepping = milliseconds { for _ in 0..<4 { if let frame = generator.step() { frames.append(frame) } } }
            var samples = 0
            let decoding = try milliseconds { samples = try decoder.append(frames: frames).size }
            #expect(samples == 4 * 1920)
            return (stepping, decoding)
        }
        let prepared = try model.preparePrompt(refAudio: reference, refText: Self.referenceText)
        print("Breeze TTFA: prepared prompt \(prepared.tokenCount) positions, \(prepared.byteCount) bytes; reference \(reference.dim(0)) samples")

        for text in Self.shortLines {
            for instruction in [Self.instruction, nil] as [String?] {
                var parts = [String: [Double]]()
                func record(_ name: String, _ value: Double) { parts[name, default: []].append(value) }
                let settings = parameters(model, seed: 42, maxFrames: 750)
                let load = loadAverage()
                for round in 0..<(rounds + 1) {
                    // Each part on its own, evaluated before the next starts.
                    var codes = MLXArray(0)
                    let encode = try milliseconds { codes = try model.encodeReference(reference); eval(codes) }
                    var prefix = MLXArray(0)
                    let prefixEmbed = try milliseconds {
                        prefix = try model.referencePrefixEmbeddings(codes: codes, refText: Self.referenceText); eval(prefix)
                    }
                    var target = MLXArray(0)
                    let targetEmbed = try milliseconds {
                        target = try model.targetEmbeddings(text: text, instruction: instruction); eval(target)
                    }
                    let prefixPrefill = milliseconds {
                        eval(model.backboneModel(inputEmbeddings: prefix, cache: model.backboneModel.makeCache())[0..., -1, 0...])
                    }
                    let targetPrefill = milliseconds {
                        eval(model.backboneModel(inputEmbeddings: target, cache: prepared.makeCache())[0..., -1, 0...])
                    }
                    let wholePrefill = milliseconds {
                        eval(model.backboneModel(
                            inputEmbeddings: concatenated([prefix, target], axis: 1),
                            cache: model.backboneModel.makeCache()
                        )[0..., -1, 0...])
                    }
                    // End to end, as a server would: make, step four frames, decode.
                    var uncached: BreezeGenerator!
                    let makeUncached = try milliseconds {
                        uncached = try model.makeGenerator(
                            text: text, instruction: instruction, refAudio: reference, refText: Self.referenceText,
                            parameters: settings, cfgScale: 1
                        )
                    }
                    let (uncachedFrames, uncachedDecode) = try firstAudio(uncached)
                    var cached: BreezeGenerator!
                    let makeCached = try milliseconds {
                        cached = try model.makeGenerator(
                            text: text, instruction: instruction, prepared: prepared, parameters: settings, cfgScale: 1
                        )
                    }
                    let (cachedFrames, cachedDecode) = try firstAudio(cached)
                    let prepare = try milliseconds {
                        _ = try model.preparePrompt(refAudio: reference, refText: Self.referenceText)
                    }
                    guard round > 0 else { continue } // warm-up
                    record("encode reference", encode)
                    record("embed prefix (ref text + codes)", prefixEmbed)
                    record("prefill prefix", prefixPrefill)
                    record("embed target (instruction + text)", targetEmbed)
                    record("prefill target after prefix", targetPrefill)
                    record("prefill prefix + target at once", wholePrefill)
                    record("uncached: makeGenerator", makeUncached)
                    record("uncached: first 4 frames", uncachedFrames)
                    record("uncached: first decode", uncachedDecode)
                    record("uncached: TTFA", makeUncached + uncachedFrames + uncachedDecode)
                    record("cached: makeGenerator", makeCached)
                    record("cached: first 4 frames", cachedFrames)
                    record("cached: first decode", cachedDecode)
                    record("cached: TTFA", makeCached + cachedFrames + cachedDecode)
                    record("preparePrompt (once per voice)", prepare)
                }
                let targetLength = try model.targetEmbeddings(text: text, instruction: instruction).dim(1)
                print("Breeze TTFA: \"\(text)\", instruction \(instruction != nil), cfg 1, target \(targetLength) positions, \(rounds) rounds, load before \(load), after \(loadAverage())")
                for name in parts.keys.sorted() {
                    let values = parts[name]!
                    print(String(format: "Breeze TTFA:   %@: median %.1f ms (min %.1f, max %.1f)",
                                 name, median(values), values.min()!, values.max()!))
                }
            }
        }
    }

    /// Wall time per second of audio for generating and then decoding the
    /// whole utterance, against stepping while stream-decoding, on the same
    /// text and seed. Slow; runs only with `BREEZE_BENCHMARK` set. Use a
    /// release build.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["BREEZE_BENCHMARK"] != nil
                   && BreezeTTSRealModelTests.referenceAudioPath != nil))
    func benchmarkStreamingDecode() async throws {
        let model = try await breezeRealModel.value
        let reference = try loadAudioArray(
            from: URL(fileURLWithPath: try #require(Self.referenceAudioPath)),
            sampleRate: model.sampleRate
        ).1
        let text = ProcessInfo.processInfo.environment["BREEZE_BENCHMARK_TEXT"] ?? Self.text
        func makeGenerator() throws -> BreezeGenerator {
            try model.makeGenerator(
                text: text, refAudio: reference, refText: Self.referenceText,
                parameters: parameters(model, seed: 42, maxFrames: 750)
            )
        }
        func seconds(_ body: () throws -> Void) rethrows -> Double {
            let start = Date()
            try body()
            return Date().timeIntervalSince(start)
        }
        var frames = [[Int32]]()
        _ = try seconds { frames = runToEnd(try makeGenerator()) } // warm up
        let audioSeconds = Double(frames.count) * 1920 / Double(model.sampleRate)
        print("Breeze benchmark: \(frames.count) frames, \(audioSeconds) s of audio")

        let rounds = Int(ProcessInfo.processInfo.environment["BREEZE_BENCHMARK_ROUNDS"] ?? "") ?? 3
        for round in 0..<rounds {
            let whole = try seconds {
                let generator = try makeGenerator()
                eval(try model.decode(frames: runToEnd(generator)))
            }
            print("Breeze benchmark round \(round): generate + whole decode: \(whole / audioSeconds) s per audio second")
            for chunkFrames in [1, 2, 4, 25] {
                let streamed = try seconds {
                    let generator = try makeGenerator()
                    let decoder = try model.makeStreamingDecoder(chunkFrames: chunkFrames)
                    while let frame = generator.step() {
                        _ = try decoder.append(frames: [frame])
                    }
                    _ = try decoder.finish()
                }
                print("Breeze benchmark round \(round): step + streaming decode, chunkFrames \(chunkFrames): \(streamed / audioSeconds) s per audio second")
            }
            let generateOnly = try seconds { _ = runToEnd(try makeGenerator()) }
            let decodeOnly = try seconds { eval(try model.decode(frames: frames)) }
            print("Breeze benchmark round \(round): generate only \(generateOnly / audioSeconds), whole decode only \(decodeOnly / audioSeconds) s per audio second")
            for chunkFrames in [1, 2, 4, 25] {
                let streamOnly = try seconds { _ = try streamDecode(model, frames, chunkFrames: chunkFrames, cadence: 1) }
                print("Breeze benchmark round \(round): streaming decode only, chunkFrames \(chunkFrames): \(streamOnly / audioSeconds) s per audio second")
            }
        }

        // Past 300 frames, decode(frames:) restarts with 25 frames of context.
        let whole = try model.decode(frames: frames).asArray(Float.self)
        let streamed = try streamDecode(model, frames, chunkFrames: 1, cadence: 1)
        let split = min(300 * 1920, whole.count)
        let head = comparison(Array(streamed[..<split]), Array(whole[..<split]))
        print("Breeze benchmark: first \(split / 1920) frames: max diff \(head.maxDifference), SNR \(head.snr) dB")
        if whole.count > split {
            let tail = comparison(Array(streamed[split...]), Array(whole[split...]))
            print("Breeze benchmark: frames after 300: max diff \(tail.maxDifference), SNR \(tail.snr) dB")
            if let directory = ProcessInfo.processInfo.environment["BREEZE_STREAMING_SAMPLES_DIR"] {
                let url = URL(fileURLWithPath: directory, isDirectory: true)
                try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
                try saveAudioArray(MLXArray(streamed), sampleRate: Double(model.sampleRate),
                                   to: url.appendingPathComponent("long-clone-seed42-streamed-chunk1.wav"))
                try saveAudioArray(MLXArray(whole), sampleRate: Double(model.sampleRate),
                                   to: url.appendingPathComponent("long-clone-seed42-whole.wav"))
            }
        }
    }

    /// Per-frame cost against frame index on a long line (lark-vm9.11), as
    /// Lark runs it: cfg 1, each frame fed to a streaming decoder of 4-frame
    /// chunks. For each configuration it times the real generator, then an
    /// instrumented copy of its step that evaluates each part on its own:
    /// the first-codebook head, the repetition penalty and mask, sampling,
    /// the depth decoder, the backbone step, and the streaming decode. The
    /// instrumented copy must produce the generator's codes.
    ///
    /// Slow; runs only with `BREEZE_PERFRAME_BENCHMARK` set. Use a release
    /// build. `BREEZE_PERFRAME_TEXT` replaces the text,
    /// `BREEZE_PERFRAME_REPEAT` repeats it (joined by spaces), and
    /// `BREEZE_PERFRAME_CSV_DIR` receives one CSV of per-frame times per run.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["BREEZE_PERFRAME_BENCHMARK"] != nil
                   && BreezeTTSRealModelTests.referenceAudioPath != nil))
    func benchmarkPerFrameCost() async throws {
        let environment = ProcessInfo.processInfo.environment
        let model = try await breezeRealModel.value
        let prepared = try model.preparePrompt(refAudio: try loadReference(model), refText: Self.referenceText)
        let baseText = environment["BREEZE_PERFRAME_TEXT"]
            ?? "You don't need to try. You only need to listen to my voice, and let everything else drift away, like a boat slipping its mooring on a still evening tide, out past the harbour lights and into the quiet dark water where nothing is asked of you at all."
        let repeats = max(1, Int(environment["BREEZE_PERFRAME_REPEAT"] ?? "") ?? 1)
        let text = Array(repeating: baseText, count: repeats).joined(separator: " ")
        let maxFrames = Int(environment["BREEZE_PERFRAME_MAX_FRAMES"] ?? "") ?? 750
        let csvDirectory = environment["BREEZE_PERFRAME_CSV_DIR"].map { URL(fileURLWithPath: $0, isDirectory: true) }
        if let csvDirectory {
            try FileManager.default.createDirectory(at: csvDirectory, withIntermediateDirectories: true)
        }
        func loadAverage() -> String {
            var load = [Double](repeating: 0, count: 3)
            getloadavg(&load, 3)
            return load.map { String(format: "%.2f", $0) }.joined(separator: " ")
        }
        func now() -> Double { Date().timeIntervalSinceReferenceDate * 1000 }
        func megabytes(_ bytes: Int) -> String { String(format: "%.0f MB", Double(bytes) / 1_048_576) }
        /// Mean of `values` over `range`, clamped to the values present.
        func mean(_ values: [Double], _ range: Range<Int>) -> Double? {
            let clamped = range.clamped(to: 0..<values.count)
            guard !clamped.isEmpty else { return nil }
            return values[clamped].reduce(0, +) / Double(clamped.count)
        }
        func summary(_ name: String, _ values: [Double]) -> String {
            let points: [(String, Range<Int>)] = [
                ("0-50", 0..<50), ("195-205", 195..<205), ("395-405", 395..<405), ("595-605", 595..<605),
                ("last 50", max(0, values.count - 50)..<values.count),
            ]
            let parts = points.map { label, range in
                "\(label) \(mean(values, range).map { String(format: "%.1f", $0) } ?? "-")"
            }
            return "\(name): " + parts.joined(separator: ", ") + " ms"
        }
        func writeCSV(_ name: String, header: [String], rows: [[Double]]) throws {
            guard let csvDirectory else { return }
            let lines = [header.joined(separator: ",")] + rows.map { $0.map { String(format: "%.3f", $0) }.joined(separator: ",") }
            try lines.joined(separator: "\n").write(to: csvDirectory.appendingPathComponent("\(name).csv"), atomically: true, encoding: .utf8)
        }

        print("Breeze per-frame: text \(text.count) characters (\(repeats) x), maxFrames \(maxFrames), prepared prompt \(prepared.tokenCount) positions, MLX cache limit \(megabytes(Memory.cacheLimit)), memory limit \(megabytes(Memory.memoryLimit))")

        // Warm up the kernels on a short line.
        _ = runToEnd(try model.makeGenerator(
            text: Self.shortLines[1], instruction: Self.instruction, prepared: prepared,
            parameters: parameters(model, seed: 1, maxFrames: 20), cfgScale: 1
        ))

        let configurations: [(name: String, instruction: String?, penalty: Float)] = [
            ("directed-pen1.1", Self.instruction, 1.1),
            ("plain-pen1.0", nil, 1.0),
        ]
        for configuration in configurations {
            var settings = parameters(model, seed: 42, maxFrames: maxFrames)
            settings.repetitionPenalty = configuration.penalty

            // The real generator and streaming decoder, as Lark drives them.
            let loadBefore = loadAverage()
            let started = now()
            let generator = try model.makeGenerator(
                text: text, instruction: configuration.instruction, prepared: prepared,
                parameters: settings, cfgScale: 1
            )
            let decoder = try model.makeStreamingDecoder(chunkFrames: 4)
            let prefill = now() - started
            var frameTimes = [Double]()
            var samples = [Float]()
            var memory = [(frame: Int, active: Int, cache: Int)]()
            while true {
                let frameStart = now()
                guard let frame = generator.step() else { break }
                let decoded = try decoder.append(frames: [frame])
                if decoded.size > 0 { samples += decoded.asArray(Float.self) }
                frameTimes.append(now() - frameStart)
                if [1, 100, 200, 300, 400, 500, 600, 700].contains(frameTimes.count) {
                    memory.append((frameTimes.count, Memory.activeMemory, Memory.cacheMemory))
                }
            }
            samples += try decoder.finish().asArray(Float.self)
            let total = now() - started
            let codes = generator.frames
            let audioSeconds = Double(codes.count) * 1920 / Double(model.sampleRate)
            print("Breeze per-frame [\(configuration.name)] real: \(codes.count) frames (\(generator.finishReason.map { "\($0)" } ?? "-")), \(String(format: "%.2f", audioSeconds)) s audio, prefill \(String(format: "%.0f", prefill)) ms, total \(String(format: "%.0f", total)) ms, RTF \(String(format: "%.3f", total / 1000 / audioSeconds)), load before \(loadBefore), after \(loadAverage())")
            print("Breeze per-frame [\(configuration.name)] " + summary("real step+decode", frameTimes))
            print("Breeze per-frame [\(configuration.name)] memory: " + memory.map { "frame \($0.frame): active \(megabytes($0.active)), cache \(megabytes($0.cache))" }.joined(separator: "; "))
            try writeCSV("\(configuration.name)-real", header: ["frame", "ms"],
                         rows: frameTimes.enumerated().map { [Double($0.offset), $0.element] })

            // The same step, part by part, each evaluated before the next.
            let instrumentedLoad = loadAverage()
            let sampler = TopPSampler(
                temperature: settings.temperature, topP: settings.topP,
                topK: min(settings.topK, model.config.codecVocabSize), minP: settings.minP, seed: settings.seed
            )
            let cache = prepared.makeCache()
            var hidden = model.backboneModel(
                inputEmbeddings: try model.targetEmbeddings(text: text, instruction: configuration.instruction),
                cache: cache
            )[0..., -1, 0...]
            eval(hidden)
            let partDecoder = try model.makeStreamingDecoder(chunkFrames: 4)
            var frames = [[Int32]]()
            var rows = [[Double]]()
            while frames.count < maxFrames {
                let t0 = now()
                var logits = model.lmHead(hidden)
                eval(logits)
                let t1 = now()
                logits = model.applyRepetitionPenalty(
                    logits, generatedTokens: frames.map { Int($0[0]) }, penalty: configuration.penalty
                )
                logits = model.maskReservedTokens(logits, allowsEOS: true)
                eval(logits)
                let t2 = now()
                let first = model.sample(logits, sampler: sampler)
                let t3 = now()
                if first == model.config.audioVocabSize { break }
                let frame = model.depthTokens(
                    first: first, conditionalHidden: hidden, unconditionalHidden: nil, cfgScale: 1, sampler: sampler
                )
                let t4 = now()
                frames.append(frame)
                var t5 = t4
                if frames.count < maxFrames {
                    hidden = model.backboneModel(
                        inputIDs: MLXArray(frame).reshaped([1, 1, model.config.numCodebooks]), cache: cache
                    )[0..., -1, 0...]
                    eval(hidden)
                    t5 = now()
                }
                let decoded = try partDecoder.append(frames: [frame])
                if decoded.size > 0 { _ = decoded.asArray(Float.self) }
                let t6 = now()
                rows.append([Double(frames.count - 1), t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t6 - t0])
            }
            _ = try partDecoder.finish()
            #expect(frames == codes, "the instrumented step must reproduce the generator's codes")
            print("Breeze per-frame [\(configuration.name)] instrumented: \(frames.count) frames, identical to real: \(frames == codes), load before \(instrumentedLoad), after \(loadAverage())")
            let names = ["lm head", "penalty+mask", "sample", "depth (15 heads)", "backbone step", "stream decode", "total"]
            for (index, name) in names.enumerated() {
                print("Breeze per-frame [\(configuration.name)] " + summary(name, rows.map { $0[index + 1] }))
            }
            try writeCSV("\(configuration.name)-parts", header: ["frame"] + names, rows: rows)
        }
    }
}

@Suite("Orpheus decode")
struct OrpheusDecodeTests {
    @Test func windowedDecodeReturnsEachFrameOnce() {
        let numFrames = 70
        let frames = MLXArray((0..<numFrames).map { Int32($0) }).expandedDimensions(axis: 0)
        let layers = [
            frames,
            MLXArray.zeros([1, numFrames * 2], dtype: .int32),
            MLXArray.zeros([1, numFrames * 4], dtype: .int32),
        ]

        let audio = llamaDecodeWindowed(layers: layers, samplesPerFrame: 3) { window in
            repeated(window[0], count: 3, axis: 1).expandedDimensions(axis: -1)
        }

        let expected = (0..<numFrames).flatMap { Array(repeating: Int32($0), count: 3) }
        #expect(audio.asArray(Int32.self) == expected)
    }

    @Test func promptsWithoutAVoiceUseTaraUnlessCloning() {
        #expect(orpheusVoicePrompts(["One.", "Two."], voice: nil, cloning: false) == ["tara: One.", "tara: Two."])
        #expect(orpheusVoicePrompts(["One."], voice: "leo", cloning: false) == ["leo: One."])
        #expect(orpheusVoicePrompts(["One."], voice: nil, cloning: true) == ["One."])
    }

    @Test func longTextSplitsAtSentenceEnds() {
        let paragraph = (0..<40)
            .map { "Sentence number \($0) walks on down the long road home." }
            .joined(separator: " ")

        let segments = orpheusSplitLongSegment(paragraph)

        #expect(segments.count > 1)
        #expect(segments.allSatisfy { $0.count <= orpheusSegmentMaxChars && $0.hasSuffix(".") })
        #expect(segments.joined(separator: " ") == paragraph)
    }

    @Test func runOfShortSentencesIsSplitBySentenceCount() {
        let dialogue = Array(repeating: "No. Why not? Because!", count: 9).joined(separator: " ")

        let segments = orpheusSplitLongSegment(dialogue)

        #expect(segments.map { $0.filter { ".!?".contains($0) }.count } == [8, 8, 8, 3])
        #expect(segments.joined(separator: " ") == dialogue)
    }

    @Test func sentenceLongerThanASegmentIsSplitAtAComma() {
        let sentence = Array(repeating: "the road went on over the hills", count: 15).joined(separator: ", ") + "."

        let segments = orpheusSplitLongSegment(sentence)

        #expect(segments.count > 1)
        #expect(segments.allSatisfy { $0.count <= orpheusSegmentMaxChars })
        #expect(segments.dropLast().allSatisfy { $0.hasSuffix(",") })
        #expect(segments.joined(separator: " ") == sentence)
    }

    @Test(arguments: [
        (Array(repeating: "word", count: 150).joined(separator: " "), " "),
        (String(repeating: "a", count: 700), ""),
    ])
    func textWithoutSentenceEndsStillFitsTheSegmentSize(text: String, joiner: String) {
        let segments = orpheusSplitLongSegment(text)

        #expect(segments.count > 1)
        #expect(segments.allSatisfy { $0.count <= orpheusSegmentMaxChars })
        #expect(segments.joined(separator: joiner) == text)
    }
}

// MARK: - Kokoro TTS Tests

private let kokoroConfigJSON = """
{
    "model_type": "kokoro",
    "hidden_dim": 512, "n_token": 178, "dim_in": 64, "dropout": 0.2,
    "max_conv_dim": 512, "max_dur": 50, "multispeaker": false,
    "n_layer": 3, "n_mels": 80, "style_dim": 128,
    "text_encoder_kernel_size": 5, "asr_res_dim": 64,
    "vocab": {"a": 1, "b": 2, "c": 3, "h": 4, "e": 5, "l": 6, "o": 7, " ": 8},
    "plbert": {
        "num_hidden_layers": 12, "num_attention_heads": 12,
        "hidden_size": 768, "intermediate_size": 2048,
        "max_position_embeddings": 512, "embedding_size": 128,
        "inner_group_num": 1, "num_hidden_groups": 1,
        "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
        "type_vocab_size": 2, "layer_norm_eps": 1e-12
    },
    "istftnet": {
        "resblock_kernel_sizes": [3, 7, 11], "upsample_rates": [10, 6],
        "upsample_initial_channel": 512,
        "resblock_dilation_sizes": [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
        "upsample_kernel_sizes": [20, 12],
        "gen_istft_n_fft": 20, "gen_istft_hop_size": 5
    }
}
"""

private func makeKokoroConfig() throws -> KokoroConfig {
    try JSONDecoder().decode(KokoroConfig.self, from: kokoroConfigJSON.data(using: .utf8)!)
}

@Suite("KokoroTTS")
struct KokoroTTSTests {

    @Test func configDecodesFromJSON() throws {
        let config = try makeKokoroConfig()
        #expect(config.modelType == "kokoro")
        #expect(config.hiddenDim == 512)
        #expect(config.nToken == 178)
        #expect(config.dimIn == 64)
        #expect(config.dropout == 0.2)
        #expect(config.multispeaker == false)
        #expect(config.styleDim == 128)
        #expect(config.vocab["a"] == 1)
        #expect(config.vocab.count == 8)
        #expect(config.plbert.numHiddenLayers == 12)
        #expect(config.istftnet.upsampleRates == [10, 6])
    }

    @Test func configDefaultValues() throws {
        let json = """
        {
            "model_type": "kokoro", "hidden_dim": 512, "n_token": 178,
            "vocab": {"x": 1},
            "plbert": {
                "num_hidden_layers": 12, "num_attention_heads": 12,
                "hidden_size": 768, "intermediate_size": 2048,
                "max_position_embeddings": 512, "embedding_size": 128,
                "inner_group_num": 1, "num_hidden_groups": 1,
                "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
                "type_vocab_size": 2, "layer_norm_eps": 1e-12
            },
            "istftnet": {
                "resblock_kernel_sizes": [3], "upsample_rates": [10, 6],
                "upsample_initial_channel": 512,
                "resblock_dilation_sizes": [[1, 3, 5]],
                "upsample_kernel_sizes": [20, 12],
                "gen_istft_n_fft": 20, "gen_istft_hop_size": 5
            }
        }
        """.data(using: .utf8)!
        let config = try JSONDecoder().decode(KokoroConfig.self, from: json)
        #expect(config.sampleRate == 24000)
        #expect(config.dimIn == 64)
        #expect(config.dropout == 0.2)
        #expect(config.maxConvDim == 512)
        #expect(config.maxDur == 50)
        #expect(config.nLayer == 3)
        #expect(config.nMels == 80)
        #expect(config.styleDim == 128)
        #expect(config.textEncoderKernelSize == 5)
        #expect(config.asrResDim == 64)
        #expect(config.voicesPath == nil)
        #expect(config.voiceAliases == nil)
        #expect(config.speedPriors == nil)
        #expect(config.quantization == nil)
    }

    @Test func configDecodesQuantizationAlias() throws {
        let json = """
        {
            "model_type": "kokoro", "hidden_dim": 512, "n_token": 178,
            "vocab": {"x": 1},
            "quantization_config": {"group_size": 64, "bits": 4},
            "plbert": {
                "num_hidden_layers": 12, "num_attention_heads": 12,
                "hidden_size": 768, "intermediate_size": 2048,
                "max_position_embeddings": 512, "embedding_size": 128,
                "inner_group_num": 1, "num_hidden_groups": 1,
                "hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0,
                "type_vocab_size": 2, "layer_norm_eps": 1e-12
            },
            "istftnet": {
                "resblock_kernel_sizes": [3], "upsample_rates": [10, 6],
                "upsample_initial_channel": 512,
                "resblock_dilation_sizes": [[1, 3, 5]],
                "upsample_kernel_sizes": [20, 12],
                "gen_istft_n_fft": 20, "gen_istft_hop_size": 5
            }
        }
        """.data(using: .utf8)!
        let config = try JSONDecoder().decode(KokoroConfig.self, from: json)
        #expect(config.quantization == BaseConfiguration.Quantization(groupSize: 64, bits: 4))
    }

    @Test func tokenizerConvertsCharsToIDs() throws {
        let config = try makeKokoroConfig()
        let tokens = "hello".compactMap { config.vocab[String($0)] }
        #expect(tokens == [4, 5, 6, 6, 7])
    }

    @Test func tokenizerSkipsUnknownChars() throws {
        let config = try makeKokoroConfig()
        let tokens = "a日b".compactMap { config.vocab[String($0)] }
        #expect(tokens == [1, 2])
    }

    @Test func tokenizerEmptyString() throws {
        let config = try makeKokoroConfig()
        let tokens = "".compactMap { config.vocab[String($0)] }
        #expect(tokens.isEmpty)
    }

    @Test func sanitizeSkipsPositionIds() throws {
        guard metalAvailable else { return }
        let config = try makeKokoroConfig()
        let model = KokoroModel.testInit(config: config)
        let sanitized = model.sanitize(weights: [
            "bert.embeddings.position_ids": MLXArray.zeros([1, 512]),
            "bert.encoder.position_ids": MLXArray.zeros([1]),
            "bert.embeddings.word_embeddings.weight": MLXArray.zeros([1, 1]),
        ])
        #expect(sanitized["bert.embeddings.position_ids"] == nil)
        #expect(sanitized["bert.encoder.position_ids"] == nil)
        #expect(sanitized["bert.embeddings.word_embeddings.weight"] != nil)
    }

    @Test func sanitizeRemapsLSTMKeys() throws {
        guard metalAvailable else { return }
        let config = try makeKokoroConfig()
        let model = KokoroModel.testInit(config: config)
        let sanitized = model.sanitize(weights: [
            "predictor.lstm.weight_ih_l0": MLXArray.zeros([1]),
            "predictor.lstm.weight_hh_l0": MLXArray.zeros([1]),
            "predictor.lstm.bias_ih_l0": MLXArray.zeros([1]),
            "predictor.lstm.bias_hh_l0": MLXArray.zeros([1]),
            "predictor.lstm.weight_ih_l0_reverse": MLXArray.zeros([1]),
            "predictor.lstm.weight_hh_l0_reverse": MLXArray.zeros([1]),
            "predictor.lstm.bias_ih_l0_reverse": MLXArray.zeros([1]),
            "predictor.lstm.bias_hh_l0_reverse": MLXArray.zeros([1]),
        ])
        #expect(sanitized["predictor.lstm.Wx_forward"] != nil)
        #expect(sanitized["predictor.lstm.Wh_forward"] != nil)
        #expect(sanitized["predictor.lstm.bias_ih_forward"] != nil)
        #expect(sanitized["predictor.lstm.bias_hh_forward"] != nil)
        #expect(sanitized["predictor.lstm.Wx_backward"] != nil)
        #expect(sanitized["predictor.lstm.Wh_backward"] != nil)
        #expect(sanitized["predictor.lstm.bias_ih_backward"] != nil)
        #expect(sanitized["predictor.lstm.bias_hh_backward"] != nil)
        #expect(sanitized["predictor.lstm.weight_ih_l0"] == nil)
        #expect(sanitized["predictor.lstm.weight_ih_l0_reverse"] == nil)
    }

    @Test func sanitizeRemapsLayerNormKeys() throws {
        guard metalAvailable else { return }
        let config = try makeKokoroConfig()
        let model = KokoroModel.testInit(config: config)
        let sanitized = model.sanitize(weights: [
            "bert.embeddings.LayerNorm.gamma": MLXArray.zeros([1]),
            "bert.embeddings.LayerNorm.beta": MLXArray.zeros([1]),
        ])
        #expect(sanitized["bert.embeddings.LayerNorm.weight"] != nil)
        #expect(sanitized["bert.embeddings.LayerNorm.bias"] != nil)
        #expect(sanitized["bert.embeddings.LayerNorm.gamma"] == nil)
    }

    @Test func sanitizeRemapsAlphaKeys() throws {
        guard metalAvailable else { return }
        let config = try makeKokoroConfig()
        let model = KokoroModel.testInit(config: config)
        let sanitized = model.sanitize(weights: [
            "decoder.generator.resblocks.0.alpha1.0": MLXArray.zeros([1]),
            "decoder.generator.resblocks.0.alpha2.0": MLXArray.zeros([1]),
        ])
        #expect(sanitized["decoder.generator.resblocks.0.alpha1_0"] != nil)
        #expect(sanitized["decoder.generator.resblocks.0.alpha2_0"] != nil)
    }

    @Test func sanitizeTransposesF0NProj() throws {
        guard metalAvailable else { return }
        let config = try makeKokoroConfig()
        let model = KokoroModel.testInit(config: config)
        let w = MLXArray(Array(stride(from: Float(0), to: 24, by: 1))).reshaped([2, 3, 4])
        let sanitized = model.sanitize(weights: [
            "predictor.F0_proj.weight": w,
            "predictor.N_proj.weight": w,
        ])
        #expect(sanitized["predictor.F0_proj.weight"]!.shape == [2, 4, 3])
        #expect(sanitized["predictor.N_proj.weight"]!.shape == [2, 4, 3])
    }

    @Test func sanitizeTransposesNoiseConvs() throws {
        guard metalAvailable else { return }
        let config = try makeKokoroConfig()
        let model = KokoroModel.testInit(config: config)
        let w = MLXArray(Array(stride(from: Float(0), to: 24, by: 1))).reshaped([2, 3, 4])
        let sanitized = model.sanitize(weights: [
            "decoder.generator.noise_convs.0.weight": w,
        ])
        #expect(sanitized["decoder.generator.noise_convs.0.weight"]!.shape == [2, 4, 3])
    }

    @Test func sanitizeTransposesNonCanonicalWeightV() throws {
        guard metalAvailable else { return }
        let config = try makeKokoroConfig()
        let model = KokoroModel.testInit(config: config)
        let canonical = MLXArray.zeros([8, 3, 3])
        let nonCanonical = MLXArray.zeros([3, 8, 1])
        let sanitized = model.sanitize(weights: [
            "text_encoder.cnn.0.0.weight_v": canonical,
            "decoder.encode.conv1.weight_v": nonCanonical,
        ])
        #expect(sanitized["text_encoder.cnn.0.0.weight_v"]!.shape == [8, 3, 3])
        #expect(sanitized["decoder.encode.conv1.weight_v"]!.shape == [3, 1, 8])
    }

    @Test func factoryInfersKokoroModelType() {
        let repoNames = ["mlx-community/Kokoro-82M-bf16", "mlx-community/kokoro-v1-8bit"]
        for name in repoNames {
            #expect(name.lowercased().contains("kokoro"))
        }
    }

    @Test func configDecodesMinimalPLBert() throws {
        let json = """
        {
            "model_type": "kokoro", "hidden_dim": 512, "n_token": 178,
            "vocab": {"x": 1},
            "plbert": {
                "hidden_size": 768, "num_attention_heads": 12,
                "intermediate_size": 2048, "max_position_embeddings": 512,
                "num_hidden_layers": 12, "dropout": 0.1
            },
            "istftnet": {
                "resblock_kernel_sizes": [3], "upsample_rates": [10, 6],
                "upsample_initial_channel": 512,
                "resblock_dilation_sizes": [[1, 3, 5]],
                "upsample_kernel_sizes": [20, 12],
                "gen_istft_n_fft": 20, "gen_istft_hop_size": 5
            }
        }
        """.data(using: .utf8)!
        let config = try JSONDecoder().decode(KokoroConfig.self, from: json)
        #expect(config.plbert.hiddenSize == 768)
        #expect(config.plbert.embeddingSize == 128)
        #expect(config.plbert.innerGroupNum == 1)
        #expect(config.plbert.numHiddenGroups == 1)
        #expect(config.plbert.hiddenDropoutProb == 0.1)
        #expect(config.plbert.typeVocabSize == 2)
    }
}

struct KokoroLexiconTests {

    @Test func accentedWordsUseTheirASCIIEntry() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try Data(#"{"cafe": "kæfˈA", "naive": "nɑˈiv"}"#.utf8).write(to: dir.appendingPathComponent("us_gold.json"))
        try Data("{}".utf8).write(to: dir.appendingPathComponent("us_silver.json"))
        let lexicon = Lexicon(british: false, directory: dir)

        func phonemes(_ word: String) -> String? {
            lexicon.transcribe(MToken(text: word, tokenRange: word.startIndex..<word.endIndex, whitespace: ""), ctx: TokenContext()).0
        }
        #expect(phonemes("café") == phonemes("cafe"))
        #expect(phonemes("naïve") == phonemes("naive"))
        #expect(phonemes("café") != nil)
    }
}

// MARK: - Kokoro Multilingual Processor Tests

@Suite("KokoroMultilingualProcessor")
struct KokoroMultilingualProcessorTests {

    @Test func languageForVoiceInfersCorrectly() {
        #expect(KokoroMultilingualProcessor.languageForVoice("af_heart") == "en-us")
        #expect(KokoroMultilingualProcessor.languageForVoice("am_adam") == "en-us")
        #expect(KokoroMultilingualProcessor.languageForVoice("bf_emma") == "en-gb")
        #expect(KokoroMultilingualProcessor.languageForVoice("ef_dora") == "es")
        #expect(KokoroMultilingualProcessor.languageForVoice("ff_siwis") == "fr")
        #expect(KokoroMultilingualProcessor.languageForVoice("hf_alpha") == "hi")
        #expect(KokoroMultilingualProcessor.languageForVoice("if_sara") == "it")
        #expect(KokoroMultilingualProcessor.languageForVoice("jf_alpha") == "ja")
        #expect(KokoroMultilingualProcessor.languageForVoice("pf_dora") == "pt")
        #expect(KokoroMultilingualProcessor.languageForVoice("zf_xiaobei") == "cmn")
    }

    @Test func languageForVoiceReturnsNilForEmpty() {
        #expect(KokoroMultilingualProcessor.languageForVoice("") == nil)
    }

    @Test func languageForVoiceReturnsNilForUnknownPrefix() {
        #expect(KokoroMultilingualProcessor.languageForVoice("xf_unknown") == nil)
    }

    /// Lexicons come from the cache the processor was given, not HubCache.default.
    @Test func lexiconIsReadFromTheGivenCache() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let lexiconDir = root.appendingPathComponent("mlx-audio/beshkenadze_kokoro-ipa-lexicons")
        try FileManager.default.createDirectory(at: lexiconDir, withIntermediateDirectories: true)
        try "zorblat\tz o ɹ b l a t\n".write(
            to: lexiconDir.appendingPathComponent("es_lexicon.tsv"), atomically: true, encoding: .utf8)

        let processor = KokoroMultilingualProcessor(cache: HubCache(cacheDirectory: root))
        try await processor.prepare(for: "es")
        #expect(try processor.process(text: "zorblat", language: "es") == "zoɹblat")
    }

    @Test func processEnglishDelegatesToMisaki() async throws {
        guard metalAvailable else { return }
        let env = ProcessInfo.processInfo.environment
        guard env["MLXAUDIO_ENABLE_NETWORK_TESTS"] == "1" else {
            print("Skipping network test. Set MLXAUDIO_ENABLE_NETWORK_TESTS=1 to enable.")
            return
        }
        let processor = KokoroMultilingualProcessor()
        try await processor.prepare(for: "en-us")
        let result = try processor.process(text: "hello", language: "en-us")
        #expect(!result.isEmpty)
        #expect(result != "hello")
    }

    @Test func processEnglishGBDelegatesToMisaki() async throws {
        guard metalAvailable else { return }
        let env = ProcessInfo.processInfo.environment
        guard env["MLXAUDIO_ENABLE_NETWORK_TESTS"] == "1" else {
            print("Skipping network test. Set MLXAUDIO_ENABLE_NETWORK_TESTS=1 to enable.")
            return
        }
        let processor = KokoroMultilingualProcessor()
        try await processor.prepare(for: "en-gb")
        let result = try processor.process(text: "hello", language: "en-gb")
        #expect(!result.isEmpty)
        #expect(result != "hello")
    }

    @Test func processNilLanguageDefaultsToEnglish() async throws {
        guard metalAvailable else { return }
        let env = ProcessInfo.processInfo.environment
        guard env["MLXAUDIO_ENABLE_NETWORK_TESTS"] == "1" else {
            print("Skipping network test. Set MLXAUDIO_ENABLE_NETWORK_TESTS=1 to enable.")
            return
        }
        let processor = KokoroMultilingualProcessor()
        try await processor.prepare(for: "en-us")
        let result = try processor.process(text: "hello", language: nil)
        #expect(!result.isEmpty)
        #expect(result != "hello")
    }

    @Test func processUnsupportedLanguageThrows() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        #expect(throws: LexiconError.self) {
            try processor.process(text: "test", language: "xyz")
        }
    }

    @Test func processLexiconLangWithoutDownloadThrows() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor(lexiconRepo: "nonexistent/repo")
        #expect(throws: LexiconError.self) {
            try processor.process(text: "hola", language: "es")
        }
    }

    @Test func processNeuralLangWithoutModelThrows() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor(neuralG2PRepo: "nonexistent/repo")
        #expect(throws: LexiconError.self) {
            try processor.process(text: "こんにちは", language: "ja")
        }
    }

    @Test func splitWordsCJKSplitsByCharacter() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let tokens = processor.splitWords(text: "こんにちは世界", lang: "ja")
        #expect(tokens == ["こ", "ん", "に", "ち", "は", "世", "界"])
    }

    @Test func splitWordsCJKSkipsWhitespace() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let tokens = processor.splitWords(text: "你好 世界", lang: "cmn")
        #expect(tokens == ["你", "好", "世", "界"])
    }

    @Test func splitWordsRegularSplitsByPunctuation() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let tokens = processor.splitWords(text: "hola, mundo!", lang: "es")
        #expect(tokens == ["hola", ",", "mundo", "!"])
    }

    @Test func splitWordsHindiSplitsBySpace() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let tokens = processor.splitWords(text: "नमस्ते दुनिया", lang: "hi")
        #expect(tokens == ["नमस्ते", "दुनिया"])
    }

    @Test func lookupWordDirectMatch() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let lexicon = ["hola": "ˈola", "mundo": "ˈmundo"]
        #expect(processor.lookupWord("hola", lexicon: lexicon) == "ˈola")
        #expect(processor.lookupWord("mundo", lexicon: lexicon) == "ˈmundo")
    }

    @Test func lookupWordFallsBackToOriginal() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let lexicon = ["hola": "ˈola"]
        #expect(processor.lookupWord("unknown", lexicon: lexicon) == "unknown")
    }

    @Test func lookupWordAccentStrippedFallback() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let lexicon = ["mas": "ˈmas"]
        #expect(processor.lookupWord("más", lexicon: lexicon) == "ˈmas")
    }

    @Test func phonemizePreservesPunctuation() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let lexicon = ["hola": "ˈola", "mundo": "ˈmundo"]
        let result = processor.phonemize(text: "Hola, mundo!", lexicon: lexicon)
        #expect(result == "ˈola , ˈmundo !")
    }

    @Test func phonemizePassesThroughUnknownWords() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let lexicon = ["hola": "ˈola"]
        let result = processor.phonemize(text: "hola xyz", lexicon: lexicon)
        #expect(result.contains("ˈola"))
        #expect(result.contains("xyz"))
    }

    @Test func phonemizeHandlesEmptyText() {
        guard metalAvailable else { return }
        let processor = KokoroMultilingualProcessor()
        let result = processor.phonemize(text: "", lexicon: [:])
        #expect(result.isEmpty)
    }

    @Test func initDefaultRepos() async throws {
        guard metalAvailable else { return }
        let env = ProcessInfo.processInfo.environment
        guard env["MLXAUDIO_ENABLE_NETWORK_TESTS"] == "1" else {
            print("Skipping network test. Set MLXAUDIO_ENABLE_NETWORK_TESTS=1 to enable.")
            return
        }
        let processor = KokoroMultilingualProcessor()
        try await processor.prepare(for: "en-us")
        let result = try processor.process(text: "hello", language: "en-us")
        #expect(!result.isEmpty)
    }

    @Test func prepareForEnglishSupportsAllEnglishVariants() async throws {
        guard metalAvailable else { return }
        let env = ProcessInfo.processInfo.environment
        guard env["MLXAUDIO_ENABLE_NETWORK_TESTS"] == "1" else {
            print("Skipping network test. Set MLXAUDIO_ENABLE_NETWORK_TESTS=1 to enable.")
            return
        }
        let processor = KokoroMultilingualProcessor()
        try await processor.prepare(for: "en-us")
        try await processor.prepare(for: "en-gb")
        try await processor.prepare(for: "en")
    }
}

private func makeTinyIndexTTSWeights(config: IndexTTSConfig) -> [String: MLXArray] {
    let core = IndexTTSCore(config: config)
    return Dictionary(uniqueKeysWithValues: core.parameters().flattened().map { key, value in
        (key, MLXArray.zeros(value.shape))
    })
}

private func makeTinyIndexTTSTokenizer() throws -> SentencePieceTokenizer {
    let json = """
    {
      "model": {
        "type": "BPE",
        "unk_id": 0,
        "vocab": [
          ["<unk>", 0.0],
          ["▁", -100.0],
          ["A", -100.0],
          ["▁A", -1.0]
        ]
      }
    }
    """
    return try SentencePieceTokenizer(tokenizerJSONData: Data(json.utf8))
}

private func makeTinyIndexTTSVocoder(config: IndexTTSConfig) -> IndexTTSBigVGANConditioning {
    let speakerConfig = MLXAudioCodecs.EcapaTdnnConfig(
        inputSize: config.bigvgan.numMels,
        channels: 8,
        embedDim: config.bigvgan.speakerEmbeddingDim,
        attentionChannels: 4,
        res2netScale: 8,
        seChannels: 4,
        globalContext: true,
        reflectPadding: true
    )
    let vocoder = IndexTTSBigVGANConditioning(config: config.bigvgan, speakerEncoderConfig: speakerConfig)
    vocoder.train(false)
    return vocoder
}

// MARK: - IndexTTS Tests

@Suite("IndexTTS Tests")
struct IndexTTSTests {
    @Test func configDecodesPythonStyleJSON() throws {
        let json = """
        {
          "model_type": "indextts",
          "sample_rate": 24000,
          "tokenizer_name": "IndexTeam/IndexTTS-1.5",
          "bigvgan": {
            "num_mels": 100,
            "gpt_dim": 1024,
            "speaker_embedding_dim": 192,
            "cond_d_vector_in_each_upsampling_layer": true
          },
          "gpt": {
            "model_dim": 8,
            "heads": 2,
            "layers": 1,
            "max_mel_tokens": 8,
            "max_text_tokens": 8,
            "number_text_tokens": 16,
            "number_mel_codes": 8,
            "start_mel_token": 6,
            "stop_mel_token": 7,
            "start_text_token": 14,
            "stop_text_token": 15,
            "use_mel_codes_as_input": true,
            "mel_length_compression": 2,
            "condition_type": "conformer_perceiver",
            "max_conditioning_inputs": 1,
            "condition_num_latent": 2,
            "condition_module": {
              "input_size": 4,
              "output_size": 8,
              "num_blocks": 1,
              "linear_units": 16,
              "attention_heads": 2,
              "perceiver_mult": 2
            }
          }
        }
        """
        let config = try JSONDecoder().decode(IndexTTSConfig.self, from: Data(json.utf8))
        #expect(config.modelType == "indextts")
        #expect(config.bigvgan.gptDim == 1024)
        #expect(config.gpt.conditionModule.outputSize == 8)
        #expect(config.gpt.conditionNumLatent == 2)
    }

    @Test func resolvesTokenizerModelFromHuggingFaceSnapshotCache() throws {
        let modelDir = try makeTemporaryArtifactDirectory(prefix: "indextts-model")
        defer { cleanupTemporaryArtifactDirectory(modelDir) }
        let cacheDir = try makeTemporaryArtifactDirectory(prefix: "indextts-cache")
        defer { cleanupTemporaryArtifactDirectory(cacheDir) }

        let cache = HubCache(cacheDirectory: cacheDir)
        let repoID = try #require(Repo.ID(rawValue: "mlx-community/IndexTTS"))
        let repoDir = cache.repoDirectory(repo: repoID, kind: .model)
        let revision = "abc123"
        let snapshotDir = repoDir.appendingPathComponent("snapshots").appendingPathComponent(revision)
        let refsDir = repoDir.appendingPathComponent("refs")
        try FileManager.default.createDirectory(at: snapshotDir, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: refsDir, withIntermediateDirectories: true)

        let tokenizerURL = snapshotDir.appendingPathComponent("tokenizer.model")
        try Data([0x49, 0x54, 0x53]).write(to: tokenizerURL)
        try writeTestFile(refsDir.appendingPathComponent("main"), contents: revision)

        let resolved = try #require(IndexTTSModel.resolveTokenizerModelURL(
            from: modelDir,
            tokenizerName: "mlx-community/IndexTTS",
            cache: cache
        ))
        #expect(resolved.standardizedFileURL.path == tokenizerURL.standardizedFileURL.path)
    }

    @Test func fromPretrainedDownloadsRootTokenizerModelSidecar() {
        #expect(IndexTTSModel.additionalDownloadPatterns.contains("*.model"))
    }

    @Test func defaultSamplingParametersMatchPythonForIndexTTS() {
        let model = IndexTTSModel(config: .tinyForTests())
        #expect(model.defaultGenerationParameters.temperature == 0.8)
        #expect(model.defaultGenerationParameters.topK == 30)
        #expect(model.defaultGenerationParameters.topP == 1.0)
    }

    @Test func normalizerTokenizesCJKAndUppercasesASCII() {
        let cases = [
            (
                "hello  世界",
                "hello  世界",
                "HELLO 世 界"
            ),
            (
                "What's this? It's $12,345.",
                "What is this? It is twelve thousand three hundred forty five dollars.",
                "WHAT IS THIS? IT IS TWELVE THOUSAND THREE HUNDRED FORTY FIVE DOLLARS."
            ),
            (
                "call 1 2 3 now",
                "call one two three now",
                "CALL ONE TWO THREE NOW"
            ),
            (
                "hello: world; ok",
                "hello, world, ok",
                "HELLO, WORLD, OK"
            ),
            (
                "你好：世界！",
                "你好,世界!",
                "你 好 , 世 界 !"
            ),
            (
                "ju4 xue2",
                "JV4 XVE2",
                "JV4 XVE2"
            ),
            (
                "1,234 bottles",
                "one thousand two hundred thirty four bottles",
                "ONE THOUSAND TWO HUNDRED THIRTY FOUR BOTTLES"
            ),
            (
                "hello...world",
                "hello…world",
                "HELLO…WORLD"
            ),
        ]

        for (input, expectedNormalized, expectedTokenized) in cases {
            let normalized = IndexTTSTextNormalizer.normalize(input)
            #expect(normalized == expectedNormalized)
            #expect(IndexTTSTextNormalizer.tokenizeByCJKChar(normalized) == expectedTokenized)
        }
    }

    @Test func normalizerReadsDollarsAndCentsSeparately() {
        let cases = [
            ("It costs $2.50 today.", "It costs two dollars fifty cents today."),
            ("Pay $1,299.99 now.", "Pay one thousand two hundred ninety nine dollars ninety nine cents now."),
            ("It costs $0.99 each.", "It costs ninety nine cents each."),
            ("It costs $3.5.", "It costs three dollars fifty cents."),
            ("Only $1 left.", "Only one dollar left."),
            ("It costs $5.", "It costs five dollars."),
            ("I have $5 10 apples.", "I have five dollars ten apples."),
            ("Prices: $5,$10,$20.", "Prices, five dollars,ten dollars,twenty dollars."),
            ("Pay $5, or $10.", "Pay five dollars, or ten dollars."),
            (
                "Prices: $1,000,$2,500.25.",
                "Prices, one thousand dollars,two thousand five hundred dollars twenty five cents."
            ),
        ]

        for (input, expected) in cases {
            #expect(IndexTTSTextNormalizer.normalize(input) == expected)
        }
    }

    @Test func referenceAudioMelFeaturesFeedConditioningPath() throws {
        let config = IndexTTSConfig.tinyForTests()
        let model = IndexTTSModel(config: config)
        let mono = MLXArray((0..<512).map { i in
            Float(sin(Double(i) * 2.0 * Double.pi / 64.0))
        })
        let stereo = MLX.concatenated([
            mono.expandedDimensions(axis: 1),
            (mono * MLXArray(0.5)).expandedDimensions(axis: 1),
        ], axis: 1)

        let features = try model.referenceFeatures(
            from: stereo,
            sampleRate: config.sampleRate,
            nFft: 64,
            hopLength: 16
        )
        eval(features)
        #expect(features.shape[0] == 1)
        #expect(features.shape[1] > 0)
        #expect(features.shape[2] == config.gpt.conditionModule.inputSize)
        #expect(features[0, 0, 0].item(Float.self).isFinite)

        let prepared = try model.core.prepareInputEmbedding(textTokenIDs: [1], referenceFeatures: features)
        eval(prepared.embeddings)
        #expect(prepared.conditioningTokenCount == config.gpt.conditionNumLatent)
    }

    @Test func sanitizerDropsUnsupportedPiecesAndRemapsRawPerceiver() {
        let sanitized = IndexTTSModel.sanitize(weights: [
            "num_batches_tracked": MLXArray.zeros([1]),
            "conditioning_encoder.embed.conv.0.weight": MLXArray.ones([2, 3, 4]),
            "conditioning_encoder.embed.conv.2.weight": MLXArray.ones([2, 3, 4, 1]),
            "conv_pre.weight": MLXArray.ones([2, 3, 4]),
            "gpt.h.0.attn.c_attn.weight": MLXArray.ones([8, 24]),
            "perceiver_encoder.layers.0.0.to_kv.weight": MLXArray.ones([16, 8]),
            "perceiver_encoder.layers.0.1.0.bias": MLXArray.ones([32]),
            "perceiver_encoder.norm.gamma": MLXArray.ones([8]),
        ])

        #expect(sanitized["conditioning_encoder.embed.conv.0.weight"]?.shape == [2, 4, 3])
        #expect(sanitized["conditioning_encoder.embed.conv.1.weight"]?.shape == [2, 4, 1, 3])
        #expect(sanitized["conv_pre.weight"] == nil)
        #expect(sanitized["gpt.h.0.attn.c_attn.weight"]?.shape == [24, 8])
        #expect(sanitized["perceiver_encoder.layers.0.attention.linear_k.weight"]?.shape == [8, 8])
        #expect(sanitized["perceiver_encoder.layers.0.attention.linear_v.weight"]?.shape == [8, 8])
        #expect(sanitized["perceiver_encoder.layers.0.feed_forward.w_1.bias"]?.shape == [32])
        #expect(sanitized["perceiver_encoder.norm.weight"]?.shape == [8])

        let converted = IndexTTSModel.sanitize(weights: [
            "perceiver_encoder.layers.0.0.linear_q.weight": MLXArray.ones([8, 16]),
            "perceiver_encoder.layers.0.0.linear_k.weight": MLXArray.ones([8, 16]),
            "perceiver_encoder.layers.0.0.linear_v.weight": MLXArray.ones([8, 16]),
            "perceiver_encoder.layers.0.0.linear_out.weight": MLXArray.ones([16, 8]),
            "perceiver_encoder.layers.0.1.w_1.bias": MLXArray.ones([32]),
            "perceiver_encoder.layers.0.1.w_2.weight": MLXArray.ones([16, 16]),
        ])
        #expect(converted["perceiver_encoder.layers.0.attention.linear_q.weight"]?.shape == [8, 16])
        #expect(converted["perceiver_encoder.layers.0.attention.linear_k.weight"]?.shape == [8, 16])
        #expect(converted["perceiver_encoder.layers.0.attention.linear_v.weight"]?.shape == [8, 16])
        #expect(converted["perceiver_encoder.layers.0.attention.linear_out.weight"]?.shape == [16, 8])
        #expect(converted["perceiver_encoder.layers.0.feed_forward.w_1.bias"]?.shape == [32])
        #expect(converted["perceiver_encoder.layers.0.feed_forward.w_2.weight"]?.shape == [16, 16])
    }

    @Test func corePreparesPromptEmbeddingsAndLogits() throws {
        let config = IndexTTSConfig.tinyForTests()
        let core = IndexTTSCore(config: config)
        let referenceFeatures = MLXArray.zeros([1, 3, config.gpt.conditionModule.inputSize])
        let prepared = try core.prepareInputEmbedding(textTokenIDs: [1, 2], referenceFeatures: referenceFeatures)
        let expectedTextTokens = 5

        #expect(prepared.conditioningTokenCount == config.gpt.conditionNumLatent)
        #expect(prepared.textTokenCount == expectedTextTokens)
        #expect(prepared.embeddings.shape == [1, config.gpt.conditionNumLatent + expectedTextTokens, config.gpt.modelDim])

        let logits = core.logits(inputEmbeddings: prepared.embeddings)
        eval(logits)
        #expect(logits.shape == [1, config.gpt.conditionNumLatent + expectedTextTokens, config.gpt.numberMelCodes])
    }

    @Test func conformerConditioningFeedsPerceiverLatents() throws {
        let config = IndexTTSConfig.tinyForTests()
        let core = IndexTTSCore(config: config)
        let referenceFeatures = MLXArray.zeros([1, 3, config.gpt.conditionModule.inputSize])
        let conditioning = try core.getConditioning(referenceFeatures: referenceFeatures)
        eval(conditioning)
        #expect(conditioning.shape == [1, config.gpt.conditionNumLatent, config.gpt.modelDim])
    }

    @Test func tinyGreedyMelGenerationProducesTokenIDs() throws {
        let config = IndexTTSConfig.tinyForTests()
        let core = IndexTTSCore(config: config)
        try core.update(
            parameters: ModuleParameters.unflattened(makeTinyIndexTTSWeights(config: config)),
            verify: .all
        )
        let conditioning = MLXArray.zeros([1, config.gpt.conditionNumLatent, config.gpt.modelDim])
        let generated = try core.generateMelTokens(textTokenIDs: [1], conditioningLatents: conditioning, maxTokens: 3)
        #expect(generated.tokenIDs == [0, 0, 0])
        #expect(generated.latentStates.shape == [1, 3, config.gpt.modelDim])
    }

    @Test func melSequenceStartsAtMelPositionZero() throws {
        let config = IndexTTSConfig.tinyForTests()
        let core = IndexTTSCore(config: config)
        let conditioning = MLXRandom.normal([1, config.gpt.conditionNumLatent, config.gpt.modelDim])
        let prepared = try core.prepareInputEmbedding(textTokenIDs: [1, 2], conditioningLatents: conditioning)

        // The start mel token is the last prompt row: mel embedding at mel position 0.
        let startMel = MLXArray([Int32(config.gpt.startMelToken)]).reshaped(1, 1)
        let expected = core.melEmbedding(startMel) + core.melPositionEmbedding(sequenceLength: 1)
        let last = prepared.embeddings[0..., (prepared.embeddings.dim(1) - 1)..., 0...]
        #expect(allClose(last, expected).item(Bool.self))
    }

    @Test func generatedMelTokensUseReferenceMelPositions() throws {
        // Weights and inputs from fixed keys, not the global seed, so tests running in
        // parallel can't change which tokens come out.
        let config = IndexTTSConfig.tinyForTests()
        let core = IndexTTSCore(config: config)
        let weights = core.parameters().flattened().enumerated().map { index, entry in
            (entry.0, MLXRandom.normal(entry.1.shape, scale: 0.02, key: MLXRandom.key(UInt64(index))))
        }
        try core.update(parameters: ModuleParameters.unflattened(Dictionary(uniqueKeysWithValues: weights)), verify: .all)
        let conditioning = MLXRandom.normal(
            [1, config.gpt.conditionNumLatent, config.gpt.modelDim], key: MLXRandom.key(1000)
        )
        let generated = try core.generateMelTokens(textTokenIDs: [1], conditioningLatents: conditioning, maxTokens: 2)
        try #require(generated.latentStates.dim(1) == 2)

        // Second step by hand: the first generated token sits at mel position 2, as the
        // reference's get_fixed_embedding(attention_mask length - prompt length) gives.
        let prepared = try core.prepareInputEmbedding(textTokenIDs: [1], conditioningLatents: conditioning)
        let cache = core.gpt.makeCache()
        _ = core.gpt(inputsEmbeds: prepared.embeddings, cache: cache)
        let first = MLXArray([Int32(generated.tokenIDs[0])]).reshaped(1, 1)
        let input = core.melEmbedding(first) + core.melPositionEmbedding(sequenceLength: 1, offset: 2)
        let latent = core.finalNorm(core.gpt(inputsEmbeds: input, cache: cache))
        #expect(allClose(generated.latentStates[0..., 1..<2, 0...], latent, atol: 1e-5).item(Bool.self))
    }

    @Test func bigVGANConditioningUsesPrecomputedSpeakerEmbedding() throws {
        let config = IndexTTSConfig.tinyForTests()
        let vocoder = makeTinyIndexTTSVocoder(config: config)
        let latentStates = MLXArray.zeros([1, 3, config.bigvgan.gptDim])
        let speakerEmbedding = MLXArray.zeros([1, config.bigvgan.speakerEmbeddingDim])
        let waveform = try vocoder(latentStates: latentStates, speakerEmbedding: speakerEmbedding)
        eval(waveform)
        #expect(waveform.shape == [1, 1, 3 * config.bigvgan.upsampleRates.reduce(1, *)])

        let referenceFeatures = MLXArray.zeros([1, 12, config.bigvgan.numMels])
        let extractedSpeaker = try vocoder.speakerEmbedding(referenceFeatures: referenceFeatures)
        eval(extractedSpeaker)
        #expect(extractedSpeaker.shape == [1, config.bigvgan.speakerEmbeddingDim])

        let waveformFromReference = try vocoder(
            latentStates: latentStates,
            referenceFeatures: referenceFeatures.transposed(0, 2, 1)
        )
        eval(waveformFromReference)
        #expect(waveformFromReference.shape == waveform.shape)

        let model = IndexTTSModel(config: config, vocoder: vocoder)
        let decoded = try model.decodeWaveform(latentStates: latentStates, speakerEmbedding: speakerEmbedding)
        eval(decoded)
        #expect(decoded.shape == waveform.shape)
        let decodedFromReference = try model.decodeWaveform(latentStates: latentStates, referenceFeatures: referenceFeatures)
        eval(decodedFromReference)
        #expect(decodedFromReference.shape == waveform.shape)

        let sanitized = vocoder.sanitize(weights: [
            "bigvgan.cond_layer.weight": MLXArray.ones([
                config.bigvgan.upsampleInitialChannel,
                config.bigvgan.speakerEmbeddingDim,
                1,
            ]),
            "bigvgan.speaker_encoder.blocks.0.conv.conv.weight": MLXArray.ones([
                8,
                config.bigvgan.numMels,
                5,
            ]),
            "bigvgan.ups.0.0.weight_g": MLXArray.ones([
                1,
                1,
                config.bigvgan.upsampleInitialChannel,
            ]),
            "bigvgan.ups.0.0.weight_v": MLXArray.ones([
                config.bigvgan.upsampleInitialChannel / 2,
                config.bigvgan.upsampleKernelSizes[0],
                config.bigvgan.upsampleInitialChannel,
            ]),
            "bigvgan.ups.0.0.bias": MLXArray.ones([
                config.bigvgan.upsampleInitialChannel / 2,
            ]),
        ])
        #expect(sanitized["cond_layer.weight"]?.shape == [
            config.bigvgan.upsampleInitialChannel,
            1,
            config.bigvgan.speakerEmbeddingDim,
        ])
        #expect(sanitized["speaker_encoder.block0.conv.weight"]?.shape == [
            8,
            5,
            config.bigvgan.numMels,
        ])
        #expect(sanitized["ups.0.conv.weight_g"]?.shape == [
            1,
            1,
            config.bigvgan.upsampleInitialChannel,
        ])
        #expect(sanitized["ups.0.conv.weight_v"]?.shape == [
            config.bigvgan.upsampleInitialChannel / 2,
            config.bigvgan.upsampleKernelSizes[0],
            config.bigvgan.upsampleInitialChannel,
        ])
        #expect(sanitized["ups.0.conv.bias"]?.shape == [
            config.bigvgan.upsampleInitialChannel / 2,
        ])
    }

    @Test func generateWaveformChainsConditioningMelGenerationAndVocoder() async throws {
        let config = IndexTTSConfig.tinyForTests()
        let core = IndexTTSCore(config: config)
        try core.update(
            parameters: ModuleParameters.unflattened(makeTinyIndexTTSWeights(config: config)),
            verify: .all
        )
        let model = IndexTTSModel(
            config: config,
            core: core,
            vocoder: makeTinyIndexTTSVocoder(config: config),
            tokenizer: try makeTinyIndexTTSTokenizer()
        )

        let referenceFeatures = MLXArray.zeros([1, 12, config.bigvgan.numMels])
        let waveform = try model.generateWaveform(
            textTokenIDs: [1],
            referenceFeatures: referenceFeatures,
            maxTokens: 3
        )
        eval(waveform)
        #expect(waveform.shape == [1, 1, 3 * config.bigvgan.upsampleRates.reduce(1, *)])

        let referenceSamples = (0..<2048).map { i in
            Float(sin(Double(i) * 2.0 * Double.pi / 64.0))
        }
        let generated = try await model.generate(
            text: "a",
            voice: nil,
            refAudio: (MLXArray(referenceSamples)).materialized(),
            refText: nil,
            language: nil,
            generationParameters: GenerateParameters(maxTokens: 2, temperature: 0)
        )
        eval(generated)
        #expect(generated.shape == [1, 1, 2 * config.bigvgan.upsampleRates.reduce(1, *)])

        let stream = model.generateStream(
            text: "a",
            voice: nil,
            refAudio: (MLXArray(referenceSamples)).materialized(),
            refText: nil,
            language: nil,
            generationParameters: GenerateParameters(maxTokens: 2),
            streamingInterval: 0.00025
        )
        var streamChunks: [MLXArray] = []
        for try await event in stream {
            if case .audio(let chunk) = event {
                streamChunks.append(chunk)
            }
        }
        #expect(streamChunks.count == 1)
    }

    @Test func ttsFactoryLoadsLocalIndexTTSFixture() async throws {
        let config = IndexTTSConfig.tinyForTests()
        let weights = makeTinyIndexTTSWeights(config: config)

        let fixtureDir = try makeTemporaryArtifactDirectory(prefix: "indextts-fixture")
        defer { cleanupTemporaryArtifactDirectory(fixtureDir) }
        try JSONEncoder().encode(config).write(to: fixtureDir.appendingPathComponent("config.json"))
        try MLX.save(arrays: weights, url: fixtureDir.appendingPathComponent("model.safetensors"))

        let loaded = try await TTS.loadModel(modelRepo: fixtureDir.path, modelType: "indextts")
        let indexTTS = try #require(loaded as? IndexTTSModel)
        #expect(indexTTS.sampleRate == config.sampleRate)
        #expect(indexTTS.config.gpt.modelDim == config.gpt.modelDim)
        #expect(indexTTS.core.training == false)
        #expect(indexTTS.vocoder == nil)
    }
}
