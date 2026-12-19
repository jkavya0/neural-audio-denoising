
from pathlib import Path

import numpy as np
import torch
import onnx
import onnxruntime as ort

from python.models.denoising_model import DenoisingModel


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT_FILE = PROJECT_ROOT / "models/checkpoints/best_model.pth"
ONNX_FILE = PROJECT_ROOT / "models/denoising_model.onnx"

OPSET_VERSION = 17


def export_model():
    model = DenoisingModel()

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    dummy_input = torch.randn(1, 1, 257, 251)

    torch.onnx.export(
        model,
        dummy_input,
        str(ONNX_FILE),
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=["normalized_magnitude"],
        output_names=["estimated_mask"],
        dynamic_axes={
            "normalized_magnitude": {
                0: "batch_size",
                3: "time_frames"
            },
            "estimated_mask": {
                0: "batch_size",
                3: "time_frames"
            }
        },
        dynamo=False
    )

    print("ONNX model exported:", ONNX_FILE)


def validate_model():
    onnx_model = onnx.load(str(ONNX_FILE))
    onnx.checker.check_model(onnx_model)

    print("ONNX model structure validated.")

    session = ort.InferenceSession(
        str(ONNX_FILE),
        providers=["CPUExecutionProvider"]
    )

    model = DenoisingModel()

    checkpoint = torch.load(
        CHECKPOINT_FILE,
        map_location="cpu",
        weights_only=False
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    test_shapes = [
        (1, 1, 257, 251),
        (1, 1, 257, 626),
    ]

    for shape in test_shapes:
        test_input = np.random.randn(*shape).astype(np.float32)

        with torch.no_grad():
            pytorch_output = model(
                torch.from_numpy(test_input)
            ).numpy()

        onnx_output = session.run(
            ["estimated_mask"],
            {"normalized_magnitude": test_input}
        )[0]

        max_error = np.max(
            np.abs(pytorch_output - onnx_output)
        )

        print("\nInput shape:", shape)
        print("PyTorch output shape:", pytorch_output.shape)
        print("ONNX output shape:", onnx_output.shape)
        print(f"Maximum absolute error: {max_error:.8f}")

        np.testing.assert_allclose(
            pytorch_output,
            onnx_output,
            rtol=1e-4,
            atol=1e-5
        )

    print("\nONNX validation passed.")


def main():
    if not CHECKPOINT_FILE.exists():
        raise FileNotFoundError(CHECKPOINT_FILE)

    export_model()
    validate_model()


if __name__ == "__main__":
    main()
