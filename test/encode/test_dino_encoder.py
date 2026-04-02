import pytest

@pytest.mark.encode
def test_dino_encoder():
    import torch, os, numpy as np
    from EncoderAttack.encoder import DinoEncoder
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = DinoEncoder(device=device)
    # Test with a dummy image tensor of shape [B, C, H, W] in the range [-1, 1].
    dummy_images = torch.randn(2, 3, 256, 256).to(device)  # Batch of 2 images.
    embeddings = encoder(dummy_images)
    assert embeddings.shape[0] == 2, f"Expected batch size of 2, but got {embeddings.shape[0]}"
    assert embeddings.shape[1] > 0, f"Expected embedding dimension > 0, but got {embeddings.shape[1]}" 
    shape = embeddings.shape
    print(shape)
    
    print("DINO Encoder test passed dummy image!")
    
    from EncoderAttack import dataset_dir_path
    dataset_path = os.path.join(dataset_dir_path, "mini-imagenet")
    from datasets import load_dataset
    ds = load_dataset(dataset_path, split="test").select(range(4))
    for i in range(4):     #covert Image object to np.array, then to torch.Tensor
        image_torch_Tensor = torch.from_numpy(np.array(ds[i]['image'].convert("RGB").resize(encoder.image_size))).permute(2, 0, 1).unsqueeze(0).float() / 255.0 * 2 - 1
        image_torch_Tensor = image_torch_Tensor.to(device)
        embedding = encoder(image_torch_Tensor)
        assert embedding.shape[0] == 1, f"Expected batch size of 1, but got {embedding.shape[0]}"
        assert embedding.shape[1] > 0, f"Expected embedding dimension > 0, but got {embedding.shape[1]}"
        assert shape[1:] == embedding.shape[1:], f"Expected embedding shape {shape}, but got {embedding.shape}"
    print("DINO Encoder test passed real images!")
    
if __name__ == "__main__":
    test_dino_encoder()