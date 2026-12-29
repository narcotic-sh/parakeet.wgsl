export const PARAKEET_FP16_PACKAGE_FORMAT = "parakeet-webgpu-v1";
export const PARAKEET_FP32_PACKAGE_FORMAT =
  "parakeet-webgpu-fp32-v1";
export const PARAKEET_FP16_ENCODER_WEIGHT_FORMAT =
  "mixed-palette5-o-proj-palette6-fp16-lut";
export const PARAKEET_FP32_ENCODER_WEIGHT_FORMAT =
  "mixed-palette5-o-proj-palette6-fp32-lut";
export const PARAKEET_FP16_MANIFEST_SHA256 =
  "11a359db3d050fd82b002c745b24a5280f3ff13a76834b548df671c95c786c65";
export const PARAKEET_FP32_MANIFEST_SHA256 =
  "28dee836aefc2bfb01236fda6d10e1df7447724d2489040168549999ea267b1b";
/**
 * Cross-Origin Storage bundle identities: the manifest followed by every
 * runtime file, as `cross_origin_storage_bundle_identity()` in
 * `model/convert.py` computes them. Each follows from its manifest identity.
 */
export const PARAKEET_FP16_COS_BUNDLE = Object.freeze({
  byteLength: 405_252_493,
  sha256:
    "edecfed86c5affa8de2a997122c1f360769434391a68cb2af1262cb535b43d3e",
});
export const PARAKEET_FP32_COS_BUNDLE = Object.freeze({
  byteLength: 440_706_373,
  sha256:
    "46d0b9b800763b4b5b5662b4de7456bdbb6ba2e805dedb7d23820ff5020b85dd",
});
export const PARAKEET_FFN_SOURCE_WIDTH = 4096;
export const PARAKEET_SOURCE_REVISION =
  "ae9ad07059c7c739ffaf932226a8fe64ae2620b0";
export const PARAKEET_SOURCE_ARCHIVE_NAME =
  "parakeet-tdt-0.6b-v2.nemo";
export const PARAKEET_SOURCE_ARCHIVE_BYTE_LENGTH = 2_472_222_720;
export const PARAKEET_SOURCE_ARCHIVE_SHA256 =
  "d99e39955c9d3d0350d8fb7c75e40c64a2b2eaeb003883d7c941fd2e8747b28c";
export const PARAKEET_SOURCE_WEIGHTS_NAME = "model_weights.ckpt";
export const PARAKEET_SOURCE_WEIGHTS_BYTE_LENGTH = 2_471_920_514;
export const PARAKEET_SOURCE_WEIGHTS_SHA256 =
  "fb1cbe2765fb80c02c0f874b6ea2c2bd24048c3618c092584fd086c6366e48a9";

// The Swedish export uses the v2 encoder and packing, with a larger TDT head.
const MLX_WEIGHTS = {
  name: "model.safetensors",
  byteLength: 1_254_184_447,
  sha256: "4869f5b09d60ffa38534d5bac737b8b419c841fbf432bd4d578426c3a4303a40",
} as const;

export const PIANISSIMO_SV = {
  source: {
    repository: "KlangAI/pianissimo-sv-mlx",
    revision: "e4c01160a59e3a869ac2af8a55cb2728891da39f",
    archive: MLX_WEIGHTS,
    weights: MLX_WEIGHTS,
    license: "CC-BY-4.0",
  },
  manifest: {
    byteLength: 176_373,
    sha256: "5e7cab2603fceabfef7e33c30362eb35f50ae715fbe7bd4d5a4260d9563c7912",
  },
  bundle: {
    byteLength: 423_729_648,
    sha256: "2a79265b88073546a813d873db6f6b283f6f732926a91b1fd556db4f05a25719",
  },
  head: {
    vocabularySize: 8193,
    blankTokenId: 8192,
    jointOutputSize: 8198,
    jointStorageOutputSize: 8200,
  },
  decoderShardBytes: 35_377_920,
} as const;

export type ParakeetModelPrecision = "fp16" | "fp32";

export interface ParakeetTensorRecord {
  readonly shard: string;
  readonly byteOffset: number;
  readonly byteLength: number;
  readonly dtype: "float16" | "float32" | "uint32";
  readonly logicalShape: readonly number[];
  readonly storageShape: readonly number[];
  readonly layout: string;
}

export interface ParakeetFileRecord {
  readonly name: string;
  readonly byteLength: number;
  readonly sha256: string;
}

interface ParakeetCommonModelConfig {
  readonly sampleRate: 16000;
  readonly windowSamples: 240000;
  readonly windowSeconds: 15;
  readonly windowOverlapSeconds: 2;
  readonly featureBins: 128;
  readonly fftSize: 512;
  readonly windowSize: 400;
  readonly hopSize: 160;
  readonly preemphasis: number;
  readonly logZeroGuard: number;
  readonly normalizationEpsilon: number;
  readonly subsamplingFactor: 8;
  readonly encoderLayers: 24;
  readonly encoderHiddenSize: 1024;
  readonly attentionHeads: 8;
  readonly attentionHeadSize: 128;
  readonly convolutionKernelSize: 9;
  readonly decoderHiddenSize: 640;
  readonly decoderLayers: 2;
  readonly vocabularySize: 1025 | typeof PIANISSIMO_SV.head.vocabularySize;
  readonly blankTokenId: 1024 | typeof PIANISSIMO_SV.head.blankTokenId;
  readonly jointOutputSize: 1030 | typeof PIANISSIMO_SV.head.jointOutputSize;
  readonly jointStorageOutputSize: 1032 | typeof PIANISSIMO_SV.head.jointStorageOutputSize;
  readonly durations: readonly [0, 1, 2, 3, 4];
  readonly maxSymbolsPerStep: 10;
}

export interface ParakeetFp16ModelConfig
  extends ParakeetCommonModelConfig {
  readonly intermediateSize: typeof PARAKEET_FFN_SOURCE_WIDTH;
  readonly encoderWeightFormat:
    typeof PARAKEET_FP16_ENCODER_WEIGHT_FORMAT;
}

export interface ParakeetFp32ModelConfig
  extends ParakeetCommonModelConfig {
  readonly intermediateSize: typeof PARAKEET_FFN_SOURCE_WIDTH;
  readonly encoderWeightFormat:
    typeof PARAKEET_FP32_ENCODER_WEIGHT_FORMAT;
}

interface ParakeetManifestBase {
  readonly source: typeof PIANISSIMO_SV.source | {
    readonly repository: "nvidia/parakeet-tdt-0.6b-v2";
    readonly revision: typeof PARAKEET_SOURCE_REVISION;
    readonly archive: {
      readonly name: typeof PARAKEET_SOURCE_ARCHIVE_NAME;
      readonly byteLength: typeof PARAKEET_SOURCE_ARCHIVE_BYTE_LENGTH;
      readonly sha256: typeof PARAKEET_SOURCE_ARCHIVE_SHA256;
    };
    readonly weights: {
      readonly name: typeof PARAKEET_SOURCE_WEIGHTS_NAME;
      readonly byteLength: typeof PARAKEET_SOURCE_WEIGHTS_BYTE_LENGTH;
      readonly sha256: typeof PARAKEET_SOURCE_WEIGHTS_SHA256;
    };
    readonly license: "CC-BY-4.0";
  };
  readonly files: readonly ParakeetFileRecord[];
  readonly tensors: Readonly<Record<string, ParakeetTensorRecord>>;
}

export interface ParakeetFp16Manifest extends ParakeetManifestBase {
  readonly format: typeof PARAKEET_FP16_PACKAGE_FORMAT;
  readonly config: ParakeetFp16ModelConfig;
}

export interface ParakeetFp32Manifest extends ParakeetManifestBase {
  readonly format: typeof PARAKEET_FP32_PACKAGE_FORMAT;
  readonly config: ParakeetFp32ModelConfig;
}

export type ParakeetManifest =
  | ParakeetFp16Manifest
  | ParakeetFp32Manifest;

export function parakeetManifestPrecision(
  manifest: ParakeetManifest,
): ParakeetModelPrecision {
  return manifest.format === PARAKEET_FP16_PACKAGE_FORMAT
    ? "fp16"
    : "fp32";
}

export function parakeetManifestSha256(
  precision: ParakeetModelPrecision,
): string {
  return precision === "fp16"
    ? PARAKEET_FP16_MANIFEST_SHA256
    : PARAKEET_FP32_MANIFEST_SHA256;
}

export function parseParakeetManifest(
  value: unknown,
  pianissimoSv = false,
): ParakeetManifest {
  if (
    !isObject(value) ||
    (
      value.format !== PARAKEET_FP16_PACKAGE_FORMAT &&
      value.format !== PARAKEET_FP32_PACKAGE_FORMAT
    )
  ) {
    throw new Error(
      `Expected ${PARAKEET_FP16_PACKAGE_FORMAT} or ` +
        `${PARAKEET_FP32_PACKAGE_FORMAT} model manifest`,
    );
  }
  const expectedEncoderWeightFormat =
    value.format === PARAKEET_FP16_PACKAGE_FORMAT
      ? PARAKEET_FP16_ENCODER_WEIGHT_FORMAT
      : PARAKEET_FP32_ENCODER_WEIGHT_FORMAT;
  const source = value.source;
  const expected = pianissimoSv ? PIANISSIMO_SV.source : {
    repository: "nvidia/parakeet-tdt-0.6b-v2",
    revision: PARAKEET_SOURCE_REVISION,
    archive: {
      name: PARAKEET_SOURCE_ARCHIVE_NAME,
      byteLength: PARAKEET_SOURCE_ARCHIVE_BYTE_LENGTH,
      sha256: PARAKEET_SOURCE_ARCHIVE_SHA256,
    },
    weights: {
      name: PARAKEET_SOURCE_WEIGHTS_NAME,
      byteLength: PARAKEET_SOURCE_WEIGHTS_BYTE_LENGTH,
      sha256: PARAKEET_SOURCE_WEIGHTS_SHA256,
    },
  };
  if (
    (pianissimoSv && value.format !== PARAKEET_FP16_PACKAGE_FORMAT) ||
    !isObject(source) ||
    source.repository !== expected.repository ||
    source.revision !== expected.revision ||
    source.license !== "CC-BY-4.0" ||
    !matchesFile(source.archive, expected.archive) ||
    !matchesFile(source.weights, expected.weights)
  ) {
    throw new Error("Invalid Parakeet source metadata");
  }
  if (!isObject(value.config)) throw new Error("Invalid Parakeet model config");
  requireFixedConfig(
    value.config,
    expectedEncoderWeightFormat,
    pianissimoSv,
  );
  if (!Array.isArray(value.files) || !isObject(value.tensors)) {
    throw new Error("Invalid Parakeet package tables");
  }

  for (const file of value.files) {
    if (
      !isObject(file) ||
      typeof file.name !== "string" ||
      !isPositiveInteger(file.byteLength) ||
      typeof file.sha256 !== "string" ||
      !/^[0-9a-f]{64}$/.test(file.sha256)
    ) {
      throw new Error("Invalid Parakeet file record");
    }
  }
  const knownFiles = new Set(value.files.map((file) => file.name));
  for (const [name, tensor] of Object.entries(value.tensors)) {
    if (
      !isObject(tensor) ||
      typeof tensor.shard !== "string" ||
      !knownFiles.has(tensor.shard) ||
      !isNonnegativeInteger(tensor.byteOffset) ||
      tensor.byteOffset % 256 !== 0 ||
      !isPositiveInteger(tensor.byteLength) ||
      (tensor.dtype !== "float16" &&
        tensor.dtype !== "float32" &&
        tensor.dtype !== "uint32") ||
      (
        value.format === PARAKEET_FP32_PACKAGE_FORMAT &&
        tensor.dtype === "float16"
      ) ||
      !isShape(tensor.logicalShape) ||
      !isShape(tensor.storageShape) ||
      typeof tensor.layout !== "string"
    ) {
      throw new Error(`Invalid packed tensor ${name}`);
    }
  }
  return value as unknown as ParakeetManifest;
}

function matchesFile(value: unknown, expected: ParakeetFileRecord): boolean {
  return isObject(value) && value.name === expected.name &&
    value.byteLength === expected.byteLength && value.sha256 === expected.sha256;
}

function requireFixedConfig(
  config: Record<string, unknown>,
  expectedEncoderWeightFormat:
    | typeof PARAKEET_FP16_ENCODER_WEIGHT_FORMAT
    | typeof PARAKEET_FP32_ENCODER_WEIGHT_FORMAT,
  pianissimoSv: boolean,
): void {
  const fixed: Readonly<Record<string, number>> = {
    sampleRate: 16000,
    windowSamples: 240000,
    windowSeconds: 15,
    windowOverlapSeconds: 2,
    featureBins: 128,
    fftSize: 512,
    windowSize: 400,
    hopSize: 160,
    preemphasis: 0.97,
    logZeroGuard: 2 ** -24,
    normalizationEpsilon: 1e-5,
    subsamplingFactor: 8,
    encoderLayers: 24,
    encoderHiddenSize: 1024,
    attentionHeads: 8,
    attentionHeadSize: 128,
    convolutionKernelSize: 9,
    decoderHiddenSize: 640,
    decoderLayers: 2,
    ...(pianissimoSv ? PIANISSIMO_SV.head : {
      vocabularySize: 1025,
      blankTokenId: 1024,
      jointOutputSize: 1030,
      jointStorageOutputSize: 1032,
    }),
    maxSymbolsPerStep: 10,
  };
  for (const [name, expected] of Object.entries(fixed)) {
    if (config[name] !== expected) {
      throw new Error(`Unsupported Parakeet config ${name}=${String(config[name])}`);
    }
  }
  if (
    !Array.isArray(config.durations) ||
    config.durations.join(",") !== "0,1,2,3,4"
  ) {
    throw new Error("Unsupported TDT duration table");
  }
  if (
    config.encoderWeightFormat !== expectedEncoderWeightFormat ||
    config.intermediateSize !== PARAKEET_FFN_SOURCE_WIDTH
  ) {
    throw new Error(
      "Unsupported Parakeet fixed encoder package contract",
    );
  }
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function isPositiveInteger(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) > 0;
}

function isNonnegativeInteger(value: unknown): value is number {
  return Number.isSafeInteger(value) && (value as number) >= 0;
}

function isShape(value: unknown): value is number[] {
  return Array.isArray(value) && value.every(isPositiveInteger);
}
