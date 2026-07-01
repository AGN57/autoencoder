import argparse
import torch
import torch.nn as nn
import torchvision
from torchvision import datasets, transforms


class Encoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )
    def forward(self, x):
        return self.net(x)

class Decoder(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 28 * 28),
            nn.Sigmoid()
        )
    def forward(self, z):
        return self.net(z).view(-1, 1, 28, 28)


def main():
    parser = argparse.ArgumentParser(description="Rekonstruksi Citra Fashion-MNIST")
    parser.add_argument('--model_enc', type=str, required=True, help="Path file encoder .pth")
    parser.add_argument('--model_dec', type=str, required=True, help="Path file decoder .pth")
    parser.add_argument('--latent_dim', type=int, required=True, help="Dimensi laten model")
    parser.add_argument('--index', type=int, required=True, help="Indeks gambar yang ingin direkonstruksi")
    args = parser.parse_args()

    # Load arsitektur dan bobot model
    encoder = Encoder(args.latent_dim)
    decoder = Decoder(args.latent_dim)
    encoder.load_state_dict(torch.load(args.model_enc, map_location=torch.device('cpu')))
    decoder.load_state_dict(torch.load(args.model_dec, map_location=torch.device('cpu')))
    encoder.eval()
    decoder.eval()

    # Load dataset
    transform = transforms.Compose([transforms.ToTensor()])
    test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=transform)
    
    img_tensor, _ = test_dataset[args.index]
    img_input = img_tensor.unsqueeze(0) 

    # Inferensi
    with torch.no_grad():
        latent_vector = encoder(img_input)
        reconstructed_img = decoder(latent_vector)

    
    torchvision.utils.save_image(img_tensor, "original.png")
    torchvision.utils.save_image(reconstructed_img, "reconstructed.png")
    
    # Gabungkan gambar
    comparison = torch.cat([img_tensor, reconstructed_img.squeeze(0)], dim=2)
    torchvision.utils.save_image(comparison, "comparison.png")

    print(f"\n[SUKSES] Berhasil merestorasi citra indeks {args.index}!")
    print("Nih 'original.png', 'reconstructed.png', sama 'comparison.png' dah disimpan nih. Tidur sono geh!")

if __name__ == "__main__":
    main()