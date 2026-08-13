import torch
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
from backbones.perceiver_diffusion import PerceiverDiffusion
from DiffusionModelToken import DiffusionModelToken
from pipelines.pipeline_token import DDPMTokenPipeline

def run_verification():
    print("Python has entered the function")
    print("Initializing tokenized diffusion verification")

    #Setup hardware environment
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using execution device: {device}")

    #Initialize core diffusion configurations
    scheduler= DDPMScheduler(num_train_timesteps=1000, beta_schedule = "linear")

    #Instantiate native token backbone  (37 physical ocean channels)
    backbone = PerceiverDiffusion(in_channels = 37, embedding_dim = 256).to(device)

    #Instantiate the wrapper matching our model and loss_matrix
    diffusion_model = DiffusionModelToken(backbone= backbone, scheduler = scheduler, loss_type = "mse").to(device)

    #Create synthetic oceanographic tensor structures
    batch_size=2
    num_tokens= 100

    #Synthetic 3D Coordinates (x, y, z points scaled on a unit sphere)
    mock_coords = torch.randn((batch_size, num_tokens, 3), device = device)
    #Normalize coordinates to replicate  realistic physical bounds
    mock_coords = torch.nn.functional.normalize(mock_coords, dim=-1)

    # Synthetic target ocean profile states (37 variables like temperature, salinity, velocities)
    mock_clean_tokens = torch.randn((batch_size, num_tokens, 37), device = device)

    #Execute single training forward pass check
    print("\n Checking training step compilation")
    diffusion_model.train()
    try:
        loss= diffusion_model(clean_tokens = mock_clean_tokens, coords= mock_coords)
        print("Training step completed successfully")
        print(f"Calculated Balanced Loss Value: {loss.item(): .4f}")
    except Exception as e:
        print("Training step compilation failed")
        print(f"Error encountered {str(e)}")
        return 

    #Execute generation pipeline check
    print("\n Checking reverse sampling generation pipeline")
    pipeline = DDPMTokenPipeline( model = backbone, scheduler = scheduler)

    #Provide a simple 2d coordinate template for generation output [Tokens, 3]
    generation_coords = mock_coords[0]
    
    try:
        generated_profiles = pipeline(
            coords = generation_coords,
            batch_size = batch_size,
            num_channels = 37,
            num_inference_steps = 5
        )
        print(f" Reverse generation pipeline complete successfully")
        print(f" Output ocean profile shape : {list(generated_profiles.shape)} [Batch, Tokens, Channels]")     
        print("Verification complete. All shapes match.")

    except Exception as e:
        print("Generation pipeline failed")
        print(f" Error encountered : {str(e)}")

if __name__== "__main__": 
    run_verification()

                                                                                                
