from spec import (
    ATTACK_METRIC_KEYS,
    DEFAULT_EXPERIMENT_CONFIG,
    DIFFUSION_GENERATOR_OUTPUT_SPEC,
    GAN_GENERATOR_OUTPUT_SPEC,
    build_project_spec_snapshot,
)
from spec.interface_contracts import (
    EncoderContract,
    EvaluatorContract,
    GeneratorContract,
    VisualizerContract,
)


class DummyEncoder:
    name = "DummyEncoder"
    device = "cpu"

    def encode(
        self,
        images,
        dim_order,
        data_range,
        target_dim_order="BCHW",
        target_data_range=(0.0, 1.0),
    ):
        return images


class DummyGenerator:
    name = "DummyGenerator"

    def forward(self, sample_dataset_slice, encoder, generate_image=True, encode_image=True):
        return [], [], None, []


class DummyEvaluator:
    name = "DummyEvaluator"

    def evaluate(self, attack_result, sample_dataset):
        return None


class DummyVisualizer:
    name = "DummyVisualizer"

    def visualize(self, attack_results_batch, epoch_id=-1):
        return None


def test_attack_metric_keys_are_stable():
    assert ATTACK_METRIC_KEYS == (
        "gt_label_id",
        "text_embedding_loss",
        "text_embedding_closest_label_id",
        "text_embedding_closest_label_same",
        "LPIPS",
        "classifier_result_id",
        "classifier_result_same",
        "image_embedding_loss",
    )


def test_generator_output_specs_match_current_implementations():
    assert DIFFUSION_GENERATOR_OUTPUT_SPEC.images.dim_order == "BCHW"
    assert DIFFUSION_GENERATOR_OUTPUT_SPEC.text_embeddings is not None
    assert DIFFUSION_GENERATOR_OUTPUT_SPEC.state.name == "start_latents"

    assert GAN_GENERATOR_OUTPUT_SPEC.images.dim_order == "BCHW"
    assert GAN_GENERATOR_OUTPUT_SPEC.text_embeddings is None
    assert GAN_GENERATOR_OUTPUT_SPEC.state.name == "gan_ws"


def test_default_config_matches_experiment_defaults():
    assert DEFAULT_EXPERIMENT_CONFIG.encoder_name == "DinoEncoder"
    assert DEFAULT_EXPERIMENT_CONFIG.generator_name == "DiffusionGenerator"
    assert DEFAULT_EXPERIMENT_CONFIG.timesteps == 20
    assert DEFAULT_EXPERIMENT_CONFIG.epochs == 100
    assert DEFAULT_EXPERIMENT_CONFIG.batch_size == 64


def test_protocols_describe_minimum_component_surface():
    assert isinstance(DummyEncoder(), EncoderContract)
    assert isinstance(DummyGenerator(), GeneratorContract)
    assert isinstance(DummyEvaluator(), EvaluatorContract)
    assert isinstance(DummyVisualizer(), VisualizerContract)


def test_project_snapshot_exposes_pipeline_and_components():
    snapshot = build_project_spec_snapshot()

    assert snapshot["project_name"] == "EncoderAttack"
    assert snapshot["pipeline"][0] == "load_image_dataset"
    assert snapshot["pipeline"][-1] == "visualize_metrics"
    assert "DinoEncoder" in snapshot["components"]["encoders"]
    assert "GanGenerator" in snapshot["components"]["generators"]