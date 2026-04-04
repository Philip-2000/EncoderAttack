
class RandomStatus:
    def __init__(self, sample_dataset):
        self.sample_dataset = sample_dataset
        
    def __len__(self):
        return len(self.sample_dataset)