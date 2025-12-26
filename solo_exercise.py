# -*- coding: utf-8 -*-
"""
Created on Fri Dec 26 17:43:47 2025

@author: taske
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

# TODO 1: Build the Generator
# Hint: Takes noise vector as input, outputs 28x28 image
# Think about: How many layers? What activations? Final activation should output values in [-1,1] using Tanh
# IMPORTANT: Use convolutional layers (nn.ConvTranspose2d or nn.Upsample + nn.Conv2d) for better image generation!
# Start with a fully connected layer to reshape noise, then use conv layers to upsample
class Generator(nn.Module):
    def __init__(self, noise_dim=100):
        super().__init__()
        # TODO: Define your network architecture
        # Remember: noise_dim -> FC layer (reshape to feature maps) -> upsample with convolutions -> 28x28 output
        # Hint: Start with something like Linear(noise_dim, 256*7*7), reshape to (256, 7, 7), then upsample
        # Use BatchNorm after conv layers for stability
        # Final activation should be Tanh (outputs [-1, 1])
        pass
    
    def forward(self, z):
        # TODO: Implement forward pass
        # Don't forget to reshape after FC layer: x.view(-1, channels, height, width)
        # Output shape should be (batch, 1, 28, 28)
        pass

# TODO 2: Build the Discriminator  
# Hint: Takes image as input, outputs single value [0,1] (fake vs real)
# Think about: Should you use ReLU or LeakyReLU? Why? (Answer: LeakyReLU prevents dead neurons)
# IMPORTANT: Use convolutional layers (nn.Conv2d) for better feature extraction!
# Add Dropout (0.3) after activations to prevent discriminator from being too strong
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        # TODO: Define your network architecture
        # Remember: (1, 28, 28) input -> conv layers (downsample) -> flatten -> FC -> 1 output
        # Hint: Use stride=2 in Conv2d to downsample: 28x28 -> 14x14 -> 7x7 -> ...
        # Use LeakyReLU(0.2) for activations
        # Add Dropout(0.3) for stability
        # Add BatchNorm for layers after the first
        # Final activation should be Sigmoid (outputs [0, 1])
        pass
    
    def forward(self, x):
        # TODO: Implement forward pass
        # Hint: Pass through conv layers, then flatten, then FC layers
        pass

# Setup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
noise_dim = 100
batch_size = 64
epochs = 100  # Increased from 50 for better convergence

# Create data and normalize to [-1, 1] for Tanh output
real_data, shape_labels = create_shapes_dataset(1000)
real_data = real_data * 2 - 1  # Scale from [0,1] to [-1,1]
dataloader = DataLoader(TensorDataset(real_data), batch_size=batch_size, shuffle=True)

# TODO 3: Initialize your networks
# Hint: Create instances of Generator and Discriminator, move to device
# After creating them, apply weight initialization:
# def weights_init(m):
#     classname = m.__class__.__name__
#     if classname.find('Conv') != -1:
#         nn.init.normal_(m.weight.data, 0.0, 0.02)
#     elif classname.find('BatchNorm') != -1:
#         nn.init.normal_(m.weight.data, 1.0, 0.02)
#         nn.init.constant_(m.bias.data, 0)
# Then call: G.apply(weights_init) and D.apply(weights_init)
G = None  # TODO
D = None  # TODO

# TODO 4: Create optimizers
# Hint: You need TWO separate optimizers, one for G and one for D
# IMPORTANT: Use DIFFERENT learning rates! Try lr=0.0002 for G and lr=0.0001 for D (slower D prevents dominance)
# Use betas=(0.5, 0.999) for Adam
opt_G = None  # TODO: Adam with lr=0.0002
opt_D = None  # TODO: Adam with lr=0.0001 (half of G's rate!)

# Loss function
criterion = nn.BCELoss()

# Track losses and accuracies
g_losses, d_losses = [], []
d_real_acc, d_fake_acc = [], []

print("Starting GAN Training...")

for epoch in range(epochs):
    g_loss_epoch, d_loss_epoch = 0, 0
    real_acc_epoch, fake_acc_epoch = 0, 0
    
    for real_imgs, in dataloader:
        real_imgs = real_imgs.to(device)
        batch_size_current = real_imgs.size(0)
        
        # TODO 5: Create labels for real and fake images
        # IMPORTANT: Use LABEL SMOOTHING to prevent discriminator from being too confident!
        # Instead of perfect 1s and 0s, use:
        # Real labels: random values between 0.7 and 0.9 (not exactly 1!)
        # Fake labels: random values between 0.0 and 0.2 (not exactly 0!)
        # Hint: torch.FloatTensor(batch_size_current, 1).uniform_(0.7, 0.9)
        # Shape should be (batch_size_current, 1)
        real_labels = None  # TODO: Use uniform_(0.7, 0.9)
        fake_labels = None  # TODO: Use uniform_(0.0, 0.2)
        
        # TODO 6: Train Discriminator
        # Step 1: Zero gradients
        # TODO
        
        # Step 2: Get discriminator's prediction on NOISY real images
        # IMPORTANT: Add small random noise to images to prevent D from being too confident
        # Hint: noise = torch.randn_like(real_imgs) * 0.05
        #       noisy_real = real_imgs + noise
        # TODO: Create noisy version of real_imgs
        real_output = None  # TODO: Pass NOISY real_imgs through D
        d_loss_real = None  # TODO: Calculate loss using criterion
        
        # Step 3: Generate fake images
        z = None  # TODO: Sample random noise (batch_size_current, noise_dim) from standard normal
        fake_imgs = None  # TODO: Pass z through G
        
        # Step 4: Get discriminator's prediction on NOISY fake images
        # Hint: Use .detach() on fake_imgs to stop gradients flowing to G
        # Add noise to fake images too: noisy_fake = fake_imgs.detach() + noise
        # TODO: Create noisy version of fake_imgs
        fake_output = None  # TODO: Pass NOISY fake_imgs through D
        d_loss_fake = None  # TODO: Calculate loss using criterion
        
        # Step 5: Combine losses and update discriminator
        d_loss = None  # TODO: Sum both losses
        # TODO: Backward pass and optimizer step
        
        # Track discriminator accuracy
        # TODO: Calculate accuracy - what % of real images did D correctly label as real (>0.5)?
        # real_acc_epoch += (real_output > 0.5).float().mean().item()
        # TODO: Calculate accuracy - what % of fake images did D correctly label as fake (<0.5)?
        # fake_acc_epoch += (fake_output < 0.5).float().mean().item()
        
        # TODO 7: Train Generator
        # Step 1: Zero gradients
        # TODO
        
        # Step 2: Generate new fake images
        z = None  # TODO: Sample new random noise
        fake_imgs = None  # TODO: Pass through G
        
        # Step 3: Get discriminator's opinion (NO NOISE this time - we want honest feedback)
        fake_output = None  # TODO: Pass fake_imgs through D (without .detach(), without noise)
        
        # Step 4: Calculate generator loss
        # Hint: Generator wants D to output 1 (think fakes are real)
        # Use torch.ones() for labels, NOT real_labels (we want perfect 1s for G's training)
        g_loss = None  # TODO: Use criterion with torch.ones(batch_size_current, 1)
        
        # Step 5: Update generator
        # TODO: Backward pass and optimizer step
        
        # Accumulate losses
        g_loss_epoch += g_loss.item()
        d_loss_epoch += d_loss.item()
    
    # TODO 8: Record average losses and accuracies
    # Hint: Divide by number of batches (len(dataloader))
    n_batches = len(dataloader)
    g_losses.append(None)  # TODO: g_loss_epoch / n_batches
    d_losses.append(None)  # TODO: d_loss_epoch / n_batches
    d_real_acc.append(None)  # TODO: real_acc_epoch / n_batches
    d_fake_acc.append(None)  # TODO: fake_acc_epoch / n_batches
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1}/{epochs}]")
        print(f"  D Loss: {d_losses[-1]:.4f} | G Loss: {g_losses[-1]:.4f}")
        print(f"  D Real Acc: {d_real_acc[-1]:.2%} | D Fake Acc: {d_fake_acc[-1]:.2%}")

print("\nTraining complete!")

# TODO 9: Create visualizations
# IMPORTANT: Create a figure with MULTIPLE subplots to show everything
# Hint: Use fig, axes = plt.subplots(2, 2, figsize=(12, 10)) or use GridSpec

# Plot 1: Training losses over time
# TODO: Plot both g_losses and d_losses on same plot
# Add a horizontal line at y=0.693 (log 2) showing the ideal loss
# plt.axhline(y=0.693, color='gray', linestyle='--', label='Ideal')

# Plot 2: Discriminator accuracies over time  
# TODO: Plot both d_real_acc and d_fake_acc
# Add a horizontal line at y=0.5 showing random guessing
# Ideal scenario: both hover around 50%!

# Plot 3: Sample of real images with CORRECT labels
# TODO: Show 2-3 real images with their correct shape labels from shape_labels list
# Remember to convert from [-1,1] to [0,1]: (img + 1) / 2

# Plot 4: Generated images
# TODO: Set G to eval mode, use torch.no_grad()
# Generate at least 6 images and display them
# Remember to convert from [-1,1] to [0,1] and clamp: torch.clamp((img + 1) / 2, 0, 1)

plt.tight_layout()
plt.savefig('my_gan_results.png', dpi=150)
plt.show()

# TODO 10: Generate and display new images in a separate figure
# Hint: Set G to eval mode, use torch.no_grad()
# Generate at least 6 images and display them
# TODO: Your visualization code here

# TODO 11: CHALLENGE - Create a 4x4 grid of generated images
# Hint: Use plt.subplots(4, 4) and loop through axes
# Don't forget to convert from [-1,1] to [0,1] and clamp values!
# TODO: Your code here

# TODO 12: CHALLENGE - Compare with real images
# Create a figure showing real vs generated side by side
# Can you tell which is which?
# TODO: Your code here

# TODO 13: CHALLENGE - Analyze training stability
# Look at your loss plots. Answer these questions:
# - Are losses converging or oscillating?
# - Is one network dominating? (Check accuracies)
# - Did you avoid mode collapse? (Are generated images diverse?)
# - What's your final D real/fake accuracy? (Ideal: ~50% each)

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

print("\n=== Self-Assessment ===")
print("1. Do your generated images look like circles and squares?")
print("2. Are the losses stable or bouncing around?")
print("3. What happens if you make G or D much bigger?")
print("4. Try changing learning rates - what breaks?")
print("5. Did you use convolutional layers? How much better are they than FC layers?")
print("6. What happens without label smoothing? (Try real_labels = 1.0)")
print("7. What happens without noise on discriminator inputs?")
print("8. Can you identify mode collapse in your generated images?")