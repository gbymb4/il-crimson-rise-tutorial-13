# -*- coding: utf-8 -*-
"""
Created on Fri Dec 26 17:31:52 2025

@author: taske
"""

# -*- coding: utf-8 -*-
"""
Fixed GAN for Shapes Generation
Addresses: mode collapse, discriminator dominance, architecture issues
"""

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# Generate dataset with proper labels
def create_shapes_dataset(n_samples=1000):
    data = []
    labels = []
    
    for _ in range(n_samples):
        img = torch.zeros(28, 28)
        shape_type = np.random.rand()
        
        if shape_type > 0.5:
            # Circle
            center = (14, 14)
            radius = np.random.randint(6, 10)
            y, x = torch.meshgrid(torch.arange(28), torch.arange(28), indexing='ij')
            mask = (x - center[0])**2 + (y - center[1])**2 <= radius**2
            img[mask] = 1.0
            labels.append('circle')
        else:
            # Square
            size = np.random.randint(10, 18)
            start = (14 - size//2, 14 - size//2)
            img[start[0]:start[0]+size, start[1]:start[1]+size] = 1.0
            labels.append('square')
            
        data.append(img)
    
    return torch.stack(data).unsqueeze(1), labels

# Convolutional Generator (much better for images)
class Generator(nn.Module):
    def __init__(self, noise_dim=100):
        super().__init__()
        # Start with 7x7 feature maps
        self.fc = nn.Linear(noise_dim, 256 * 7 * 7)
        
        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(256),
            nn.Upsample(scale_factor=2),  # 7x7 -> 14x14
            nn.Conv2d(256, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.Upsample(scale_factor=2),  # 14x14 -> 28x28
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.Conv2d(64, 1, 3, padding=1),
            nn.Tanh()
        )
    
    def forward(self, z):
        x = self.fc(z)
        x = x.view(-1, 256, 7, 7)
        return self.conv_blocks(x)

# Convolutional Discriminator with reduced capacity
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_blocks = nn.Sequential(
            nn.Conv2d(1, 32, 4, 2, 1),  # 28x28 -> 14x14
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            nn.Conv2d(32, 64, 4, 2, 1),  # 14x14 -> 7x7
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2),
            nn.Dropout(0.3),
            
            nn.Conv2d(64, 128, 3, 2, 1),  # 7x7 -> 4x4
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
        )
        
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        features = self.conv_blocks(x)
        return self.fc(features)

# Training setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
noise_dim = 100
batch_size = 64
epochs = 25
d_train_ratio = 1  # Train D once per G update (balanced)

# Create data
real_data, shape_labels = create_shapes_dataset(1500)
real_data = real_data * 2 - 1  # Scale to [-1, 1]
dataloader = DataLoader(TensorDataset(real_data), batch_size=batch_size, shuffle=True)

# Initialize networks
G = Generator(noise_dim).to(device)
D = Discriminator().to(device)

# Improved weight initialization
def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
    elif classname.find('Linear') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)

G.apply(weights_init)
D.apply(weights_init)

# Different learning rates: slower for D to prevent dominance
opt_G = optim.Adam(G.parameters(), lr=0.0002, betas=(0.5, 0.999))
opt_D = optim.Adam(D.parameters(), lr=0.0001, betas=(0.5, 0.999))  # Slower

criterion = nn.BCELoss()

# Track metrics
g_losses, d_losses = [], []
d_real_acc, d_fake_acc = [], []

print("Starting Fixed GAN Training...")
print(f"Generator parameters: {sum(p.numel() for p in G.parameters())}")
print(f"Discriminator parameters: {sum(p.numel() for p in D.parameters())}")
print(f"Training on: {device}\n")

d_update_counter = 0

for epoch in range(epochs):
    g_loss_epoch, d_loss_epoch = 0, 0
    real_acc_epoch, fake_acc_epoch = 0, 0
    
    for real_imgs, in dataloader:
        real_imgs = real_imgs.to(device)
        batch_size_current = real_imgs.size(0)
        
        # Softer label smoothing: real [0.7-0.9], fake [0.0-0.2]
        real_labels = torch.FloatTensor(batch_size_current, 1).uniform_(0.7, 0.9).to(device)
        fake_labels = torch.FloatTensor(batch_size_current, 1).uniform_(0.0, 0.2).to(device)
        
        # Train Discriminator (every d_train_ratio steps)
        if d_update_counter % d_train_ratio == 0:
            opt_D.zero_grad()
            
            # Add noise to real images (helps prevent D from being too confident)
            noise = torch.randn_like(real_imgs) * 0.05
            noisy_real = real_imgs + noise
            
            # Real images
            real_output = D(noisy_real)
            d_loss_real = criterion(real_output, real_labels)
            
            # Fake images
            z = torch.randn(batch_size_current, noise_dim, device=device)
            fake_imgs = G(z)
            
            # Add noise to fake images too
            noise = torch.randn_like(fake_imgs) * 0.05
            noisy_fake = fake_imgs.detach() + noise
            
            fake_output = D(noisy_fake)
            d_loss_fake = criterion(fake_output, fake_labels)
            
            # Total discriminator loss
            d_loss = d_loss_real + d_loss_fake
            d_loss.backward()
            opt_D.step()
            
            d_loss_epoch += d_loss.item()
            real_acc_epoch += (real_output > 0.5).float().mean().item()
            fake_acc_epoch += (fake_output < 0.5).float().mean().item()
        
        d_update_counter += 1
        
        # Train Generator
        opt_G.zero_grad()
        
        z = torch.randn(batch_size_current, noise_dim, device=device)
        fake_imgs = G(z)
        fake_output = D(fake_imgs)
        
        # Generator wants D to think fakes are real
        g_loss = criterion(fake_output, torch.ones(batch_size_current, 1, device=device))
        g_loss.backward()
        opt_G.step()
        
        g_loss_epoch += g_loss.item()
    
    # Record average metrics
    n_batches = len(dataloader)
    g_losses.append(g_loss_epoch / n_batches)
    d_losses.append(d_loss_epoch / (n_batches / d_train_ratio))
    d_real_acc.append(real_acc_epoch / (n_batches / d_train_ratio))
    d_fake_acc.append(fake_acc_epoch / (n_batches / d_train_ratio))
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"  D Loss: {d_losses[-1]:.4f} | G Loss: {g_losses[-1]:.4f}")
        print(f"  D Real Acc: {d_real_acc[-1]:.2%} | D Fake Acc: {d_fake_acc[-1]:.2%}")

print("\nTraining complete!")

# Generate and visualize results
fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(3, 4, hspace=0.3, wspace=0.3)

# Plot losses
ax1 = fig.add_subplot(gs[0, :2])
ax1.plot(g_losses, label='Generator', color='blue', linewidth=2)
ax1.plot(d_losses, label='Discriminator', color='red', linewidth=2)
ax1.axhline(y=0.693, color='gray', linestyle='--', alpha=0.5, label='Ideal (log 2)')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('Loss')
ax1.set_title('Training Losses Over Time')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot discriminator accuracy
ax2 = fig.add_subplot(gs[0, 2:])
ax2.plot(d_real_acc, label='Real Acc', color='green', linewidth=2)
ax2.plot(d_fake_acc, label='Fake Acc', color='orange', linewidth=2)
ax2.axhline(y=0.5, color='gray', linestyle='--', label='Ideal (50%)')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('Accuracy')
ax2.set_title('Discriminator Accuracy')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Show real images with correct labels
real_display = (real_data[:2].cpu() + 1) / 2
ax3 = fig.add_subplot(gs[1, 0])
ax3.imshow(real_display[0].squeeze(), cmap='gray', vmin=0, vmax=1)
ax3.set_title(f'Real: {shape_labels[0].capitalize()}')
ax3.axis('off')

ax4 = fig.add_subplot(gs[1, 1])
ax4.imshow(real_display[1].squeeze(), cmap='gray', vmin=0, vmax=1)
ax4.set_title(f'Real: {shape_labels[1].capitalize()}')
ax4.axis('off')

# Generate fake images
G.eval()
with torch.no_grad():
    z = torch.randn(6, noise_dim, device=device)
    generated = G(z).cpu()
    generated = (generated + 1) / 2  # Convert to [0,1]
    generated = torch.clamp(generated, 0, 1)

positions = [(1, 2), (1, 3), (2, 0), (2, 1), (2, 2), (2, 3)]
for idx, (row, col) in enumerate(positions):
    ax = fig.add_subplot(gs[row, col])
    ax.imshow(generated[idx].squeeze(), cmap='gray', vmin=0, vmax=1)
    ax.set_title(f'Generated {idx+1}')
    ax.axis('off')

plt.suptitle('Fixed GAN Training Results', fontsize=16, y=0.98)
plt.savefig('gan_results_fixed.png', dpi=150, bbox_inches='tight')
plt.show()

# Generate a larger grid of samples
fig, axes = plt.subplots(4, 6, figsize=(12, 8))
with torch.no_grad():
    z = torch.randn(24, noise_dim, device=device)
    generated_grid = G(z).cpu()
    generated_grid = (generated_grid + 1) / 2
    generated_grid = torch.clamp(generated_grid, 0, 1)

for idx, ax in enumerate(axes.flat):
    ax.imshow(generated_grid[idx].squeeze(), cmap='gray', vmin=0, vmax=1)
    ax.axis('off')

plt.suptitle('Gallery of Generated Images', fontsize=14, y=0.99)
plt.tight_layout()
plt.savefig('gan_grid_fixed.png', dpi=150, bbox_inches='tight')
plt.show()

# Analysis
print("\n" + "="*50)
print("TRAINING ANALYSIS")
print("="*50)
print(f"Final Generator Loss: {g_losses[-1]:.4f}")
print(f"Final Discriminator Loss: {d_losses[-1]:.4f}")
print(f"Final D Real Accuracy: {d_real_acc[-1]:.2%}")
print(f"Final D Fake Accuracy: {d_fake_acc[-1]:.2%}")
print(f"\nIdeal scenario:")
print(f"  - Both losses around 0.69 (log(2))")
print(f"  - Both accuracies around 50%")
print(f"  - This indicates Nash equilibrium!")
print(f"\nCurrent status:")
if abs(g_losses[-1] - 0.693) < 0.2 and abs(d_losses[-1] - 0.693) < 0.2:
    print(f"  ✓ Losses are near ideal - good balance!")
else:
    print(f"  ⚠ Losses deviate from ideal - training may need tuning")
if 0.4 < d_real_acc[-1] < 0.6 and 0.4 < d_fake_acc[-1] < 0.6:
    print(f"  ✓ Accuracies near 50% - generator fooling discriminator!")
else:
    print(f"  ⚠ Accuracies off balance - one network may be dominating")
print("="*50)

