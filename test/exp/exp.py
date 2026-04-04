

if __name__ == "__main__":
    from EncoderAttack.experiment import Experiment
    
    # exp = Experiment("DinoEncoder", "DiffusionGenerator", timesteps=20, labels_cnt=32, images_per_label=4, sample_data_per_image=8, epochs=100, initial_rate=4, batch_size=64)
    
    # exp = Experiment("DinoEncoder", "DiffusionGenerator", timesteps=2, labels_cnt= 2, images_per_label=2, sample_data_per_image=2, epochs=4, initial_rate=2, batch_size=1)
    
    # exp = Experiment("PEEncoder", "DiffusionGenerator", timesteps=2, labels_cnt= 2, images_per_label=2, sample_data_per_image=2, epochs=2, initial_rate=2, batch_size=1)
    
    # exp = Experiment("DinoEncoder", "GanGenerator", timesteps=2, labels_cnt= 2, images_per_label=2, sample_data_per_image=2, epochs=4, initial_rate=2, batch_size=1)
    
    # exp = Experiment("PEEncoder", "GanGenerator", timesteps=2, labels_cnt= 2, images_per_label=2, sample_data_per_image=2, epochs=2, initial_rate=2, batch_size=1)

    exp = Experiment("PEEncoder", "GanGenerator", timesteps=2, labels_cnt= 4, images_per_label=4, sample_data_per_image=4, epochs=16, initial_rate=2, batch_size=16)
    
    
    exp.run(force_run=True)
 