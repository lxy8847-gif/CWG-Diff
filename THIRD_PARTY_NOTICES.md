# Third-party notices

The standalone UNet/DDPM implementation in this project follows architectural
patterns used by the SAR-C2QM baseline and its bundled latent-diffusion/OpenAI
diffusion code, principally:

- `SAR-C2QM/src/latent-diffusion-main/ldm/modules/diffusionmodules/openaimodel.py`
- `SAR-C2QM/src/latent-diffusion-main/ldm/models/diffusion/ddpm.py`

The original pixel-space backbone was adapted for conditional diffusion.
CWG-Diff uses ten target channels and nineteen condition channels. It does not copy or import SAR-C2QM's autoencoder,
conditional encoder, latent-space pipeline, checkpoints, or runtime modules.

## Example image

The supplied covariance image is derived from NASA/JPL UAVSAR multilook
complex data, scene Rosamd_17017_18044_005_180814_L090_CX_01.
The README records its coordinates, basis and file layout.
