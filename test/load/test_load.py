
#set labels_cnt, image_per_label, sample_data_per_image
#to test the length of the dataset, and the loading speed, and also to test the attributes of the dataset
import pytest


@pytest.mark.load_data
@pytest.mark.parametrize("labels_cnt, images_per_label, sample_data_per_image", [
    (16, 4, 4), # this is the default setting in the code, and it will load 16*4=64 images in ImageNetImageDataset, and 64*4=256 sample_data in SampleDataset
    (8, 2, 2), # this will load 8*2=16 images in ImageNetImageDataset, and 16*2=32 sample_data in SampleDataset
    (4, 1, 1), # this will load 4*1=4 images in ImageNetImageDataset, and 4*1=4 sample_data in SampleDataset
])
def test_load(labels_cnt, images_per_label, sample_data_per_image):
    from EncoderAttack import ImageNetImageDataset, SampleDataset
    image_dataset = ImageNetImageDataset(labels_cnt=labels_cnt, images_per_label=images_per_label)
    sample_dataset = SampleDataset(image_dataset, sample_data_per_image=sample_data_per_image)
    assert len(image_dataset) == labels_cnt * images_per_label, f"Expected {labels_cnt * images_per_label} images, but got {len(image_dataset)}"
    assert len(sample_dataset) == labels_cnt * images_per_label * sample_data_per_image, f"Expected {labels_cnt * images_per_label * sample_data_per_image} sample_data, but got {len(sample_dataset)}"
    #test the attributes of the first sample_data
    sample_data = sample_dataset[0]
    assert hasattr(sample_data, "image_data"), "sample_data should have attribute image_data"
    assert hasattr(sample_data, "sample_id"), "sample_data should have attribute sample_id"
    assert hasattr(sample_data, "sample_dataset"), "sample_data should have attribute sample_dataset"
    assert hasattr(sample_data, "noise"), "sample_data should have attribute noise"
    assert sample_data.image_data == image_dataset[0], "sample_data's image_data should be the first image_data in image_dataset"
    assert sample_data.sample_id == "0", "sample_data's sample_id should be '0'"
    assert sample_data.sample_dataset == sample_dataset, "sample_data's sample_dataset should be the sample_dataset"
    assert sample_data.noise is None, "sample_data's noise should be None"
    #test the attributes of the first image_data
    image_data = image_dataset[0]
    assert hasattr(image_data, "image"), "image_data should have attribute image"
    assert hasattr(image_data, "label"), "image_data should have attribute label"
    assert hasattr(image_data, "image_id"), "image_data should have attribute image_id"
    assert hasattr(image_data, "label_id"), "image_data should have attribute label_id"
    assert hasattr(image_data, "dataset"), "image_data should have attribute dataset"
    assert image_data.image is not None, "image_data's image should not be None"
    assert image_data.label is not None, "image_data's label should not be None"
    assert image_data.image_id == "0", "image_data's image_id should be '0'"
    assert image_data.label_id == 0, "image_data's label_id should be 0"
    assert image_data.dataset == image_dataset, "image_data's dataset should be the image_dataset"
    

if __name__ == "__main__":
    test_load()