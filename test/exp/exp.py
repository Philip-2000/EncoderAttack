

def parse_args():
    import argparse

    parser = argparse.ArgumentParser(description="Run the experiment.")
    parser.add_argument("--encoder", type=str, default="DinoEncoder", help="The encoder to use (e.g., DinoEncoder, PEEncoder). Default is DinoEncoder.")
    parser.add_argument("--generator", type=str, default="GanGenerator", help="The generator to use (e.g., DiffusionGenerator, GanGenerator). Default is GanGenerator.")
    parser.add_argument("--timesteps", type=int, default=2, help="Number of timesteps for the experiment. Default is 2.")
    parser.add_argument("--labels_cnt", type=int, default=16, help="Number of labels to use in the experiment. Default is 16.")
    parser.add_argument("--images_per_label", type=int, default=16, help="Number of images per label. Default is 16.")
    parser.add_argument("--sample_data_per_image", type=int, default=4, help="Number of sample data points per image. Default is 4.")
    parser.add_argument("--epochs", type=int, default=40, help="Number of epochs for training. Default is 40.")
    parser.add_argument("--initial_rate", type=int, default=2, help="Initial rate of images. Default is 2.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training. Default is 16.")
    parser.add_argument("--not_force_run", action='store_false', help="Force the experiment to run even if results already exist. Default is False.")

    return parser.parse_args()



if __name__ == "__main__":
    args = parse_args()
    from EncoderAttack.experiment import Experiment
    
    # exp = Experiment("DinoEncoder", "DiffusionGenerator", timesteps=20, labels_cnt=32, images_per_label=4, sample_data_per_image=8, epochs=100, initial_rate=4, batch_size=64)
    
    # exp = Experiment("DinoEncoder", "DiffusionGenerator", timesteps=2, labels_cnt= 2, images_per_label=2, sample_data_per_image=2, epochs=4, initial_rate=2, batch_size=1)
    
    # exp = Experiment("PEEncoder", "DiffusionGenerator", timesteps=2, labels_cnt= 2, images_per_label=2, sample_data_per_image=2, epochs=2, initial_rate=2, batch_size=1)
    
    # exp = Experiment("DinoEncoder", "GanGenerator", timesteps=2, labels_cnt= 2, images_per_label=2, sample_data_per_image=2, epochs=4, initial_rate=2, batch_size=1)
    
    # exp = Experiment("PEEncoder", "GanGenerator", timesteps=2, labels_cnt= 2, images_per_label=2, sample_data_per_image=2, epochs=2, initial_rate=2, batch_size=1)

    # exp = Experiment("DinoEncoder", "GanGenerator", timesteps=2, labels_cnt= 16, images_per_label=16, sample_data_per_image=4, epochs=40, initial_rate=4, batch_size=16)
    exp = Experiment(args.encoder, args.generator, timesteps=args.timesteps, labels_cnt=args.labels_cnt, images_per_label=args.images_per_label, sample_data_per_image=args.sample_data_per_image, epochs=args.epochs, initial_rate=args.initial_rate, batch_size=args.batch_size)
    
    exp.run(force_run=not args.not_force_run)
 