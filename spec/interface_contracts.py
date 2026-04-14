from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable


ATTACK_METRIC_KEYS: tuple[str, ...] = (
    "gt_label_id",
    "text_embedding_loss",
    "text_embedding_closest_label_id",
    "text_embedding_closest_label_same",
    "LPIPS",
    "classifier_result_id",
    "classifier_result_same",
    "image_embedding_loss",
)

SUPPORTED_ENCODERS: tuple[str, ...] = ("DinoEncoder", "PEEncoder")
SUPPORTED_GENERATORS: tuple[str, ...] = ("DiffusionGenerator", "GanGenerator")
SUPPORTED_DATASETS: tuple[str, ...] = ("ImageNetImageDataset",)
SUPPORTED_RANDOM_STATUS: tuple[str, ...] = ("DiffusionStatus", "GanStatus")


@dataclass(frozen=True)
class TensorContract:
    name: str
    dim_order: str
    value_range: tuple[float, float] | None
    shape_note: str
    description: str


@dataclass(frozen=True)
class ExperimentConfigSpec:
    encoder_name: str = "DinoEncoder"
    generator_name: str = "DiffusionGenerator"
    timesteps: int = 20
    guidance_scale: float = 7.5
    labels_cnt: int = 32
    images_per_label: int = 4
    sample_data_per_image: int = 8
    epochs: int = 100
    initial_rate: int = 4
    batch_size: int = 64


@dataclass(frozen=True)
class ImageDataSpec:
    image: TensorContract = field(
        default_factory=lambda: TensorContract(
            name="image",
            dim_order="HWC",
            value_range=(0.0, 255.0),
            shape_note="(H, W, C)",
            description="Ground-truth image loaded from the source dataset.",
        )
    )
    label_field: str = "label"
    image_id_field: str = "image_id"
    image_encoding_field: str = "image_encoding"
    label_text_embedding_field: str = "label_text_embedding"


@dataclass(frozen=True)
class SampleDataSpec:
    sample_id_field: str = "sample_id"
    parent_image_field: str = "image_data"
    latent_fields: tuple[str, ...] = ("start_latent", "prompt_embed", "gan_w")
    delegated_fields: tuple[str, ...] = (
        "image",
        "label",
        "label_text_embedding",
        "image_id",
        "label_id",
        "image_encoding",
        "image_dataset",
    )


@dataclass(frozen=True)
class RandomStatusSpec:
    class_name: str
    optimized_field: str
    tensor: TensorContract
    optimizer_field: str


@dataclass(frozen=True)
class GeneratorOutputSpec:
    images: TensorContract
    image_encodings: TensorContract
    text_embeddings: TensorContract | None
    state: TensorContract


@dataclass(frozen=True)
class EvaluateResultSpec:
    metric_keys: tuple[str, ...] = ATTACK_METRIC_KEYS


@dataclass(frozen=True)
class AttackResultSpec:
    epoch_id_field: str = "epoch_id"
    noise_field: str = "noise"
    image_field: str = "image"
    text_embedding_field: str = "text_embedding"
    image_encoding_field: str = "image_encoding"
    evaluate_result_field: str = "evaluate_result"
    persisted_format: str = "torch.save(.pt)"


DEFAULT_EXPERIMENT_CONFIG = ExperimentConfigSpec()

DIFFUSION_GENERATOR_OUTPUT_SPEC = GeneratorOutputSpec(
    images=TensorContract(
        name="images",
        dim_order="BCHW",
        value_range=(0.0, 1.0),
        shape_note="(B, 3, H, W)",
        description="Decoded RGB images produced by Stable Diffusion.",
    ),
    image_encodings=TensorContract(
        name="image_encodings",
        dim_order="B*",
        value_range=None,
        shape_note="(B, D) or (B, T, D)",
        description="Encoder features of generated images.",
    ),
    text_embeddings=TensorContract(
        name="prompt_embeds",
        dim_order="BTD",
        value_range=None,
        shape_note="(B, 77, 768)",
        description="Optimized prompt embeddings for the diffusion model.",
    ),
    state=TensorContract(
        name="start_latents",
        dim_order="BCHW",
        value_range=None,
        shape_note="(B, 4, 64, 64)",
        description="Optimized DDIM latent tensors.",
    ),
)

GAN_GENERATOR_OUTPUT_SPEC = GeneratorOutputSpec(
    images=TensorContract(
        name="images",
        dim_order="BCHW",
        value_range=(0.0, 1.0),
        shape_note="(B, 3, 512, 512)",
        description="RGB images synthesized by StyleGAN3.",
    ),
    image_encodings=TensorContract(
        name="image_encodings",
        dim_order="B*",
        value_range=None,
        shape_note="(B, D) or (B, T, D)",
        description="Encoder features of generated images.",
    ),
    text_embeddings=None,
    state=TensorContract(
        name="gan_ws",
        dim_order="BD",
        value_range=None,
        shape_note="(B, 512)",
        description="Optimized StyleGAN W-space codes.",
    ),
)

DIFFUSION_RANDOM_STATUS_SPEC = RandomStatusSpec(
    class_name="DiffusionStatus",
    optimized_field="prompt_embeds + start_latents",
    tensor=DIFFUSION_GENERATOR_OUTPUT_SPEC.state,
    optimizer_field="start_latents_optimizer / prompt_embeds_optimizer",
)

GAN_RANDOM_STATUS_SPEC = RandomStatusSpec(
    class_name="GanStatus",
    optimized_field="gan_ws",
    tensor=GAN_GENERATOR_OUTPUT_SPEC.state,
    optimizer_field="gan_ws_optimizer",
)


@runtime_checkable
class EncoderContract(Protocol):
    name: str
    device: str

    def encode(
        self,
        images: Any,
        dim_order: str,
        data_range: tuple[float, float],
        target_dim_order: str = "BCHW",
        target_data_range: tuple[float, float] = (0.0, 1.0),
    ) -> Any:
        ...


@runtime_checkable
class GeneratorContract(Protocol):
    name: str

    def forward(
        self,
        sample_dataset_slice: Sequence[Any],
        encoder: EncoderContract,
        generate_image: bool = True,
        encode_image: bool = True,
    ) -> tuple[Any, Any, Any | None, Any]:
        ...


@runtime_checkable
class EvaluatorContract(Protocol):
    name: str

    def evaluate(self, attack_result: Any, sample_dataset: Any) -> None:
        ...


@runtime_checkable
class VisualizerContract(Protocol):
    name: str

    def visualize(self, attack_results_batch: Any, epoch_id: int = -1) -> None:
        ...


def build_project_spec_snapshot() -> dict[str, Any]:
    return {
        "project_name": "EncoderAttack",
        "objective": "Optimize generator-side latent variables so generated images match target encoder features.",
        "pipeline": (
            "load_image_dataset",
            "expand_sample_dataset",
            "encode_ground_truth_images",
            "initialize_generator_state",
            "generate_images",
            "encode_generated_images",
            "evaluate_metrics",
            "update_random_status",
            "persist_attack_results",
            "visualize_metrics",
        ),
        "components": {
            "encoders": SUPPORTED_ENCODERS,
            "generators": SUPPORTED_GENERATORS,
            "datasets": SUPPORTED_DATASETS,
            "random_status": SUPPORTED_RANDOM_STATUS,
        },
        "generator_outputs": {
            "DiffusionGenerator": DIFFUSION_GENERATOR_OUTPUT_SPEC,
            "GanGenerator": GAN_GENERATOR_OUTPUT_SPEC,
        },
        "result_schema": AttackResultSpec(),
        "metric_schema": EvaluateResultSpec(),
        "defaults": DEFAULT_EXPERIMENT_CONFIG,
    }