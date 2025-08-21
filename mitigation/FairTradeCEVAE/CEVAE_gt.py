import pandas as pd
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torch.optim as optim
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

# Set seeds
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Ensure deterministic behavior
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# Define a simple MLP for encoder and decoder networks
class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=64):
        """
        A simple Multi-Layer Perceptron (MLP) for encoding and decoding.
        Args:
            in_dim (int): Input dimension.
            out_dim (int): Output dimension.
            hidden_dim (int): Hidden layer dimension.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim)
        )
    def forward(self, x):
        """
        Forward pass through the MLP.
        Args:
            x (torch.Tensor): Input tensor.
        Returns:
            torch.Tensor: Output tensor after passing through the MLP.
        """
        return self.net(x)

# Define the adapted CEVAE model
class AdaptedCEVAE_gt(nn.Module):
    def __init__(self, z_dim=20):
        """
        Adapted CEVAE model for the validation framework.
        Args:
            z_dim (int): Dimension of the latent variable z.
        """
        super().__init__()
        self.z_dim = z_dim
        
        # Inference network: q(z | A1, A2, X1, X2, X3, X4, M, Y)
        self.encoder = MLP(in_dim=8, out_dim=2 * z_dim)
        
        # Generative model: p(A1, A2, X1, X2, X3, X4, M, Y | z)
        self.p_A1 = MLP(z_dim, 1)
        self.p_A2 = MLP(z_dim, 1)
        
        self.p_X1 = MLP(z_dim + 1, 1)
        self.p_X2 = MLP(z_dim + 1, 3)
        
        self.p_X3 = MLP(z_dim + 1, 1)
        self.p_M  = MLP(z_dim + 1, 4)
        self.p_X4 = MLP(z_dim + 1, 9)
        
        self.p_Y = MLP(z_dim + 6, 1)

    def encode(self, A1, A2, X1, X2, X3, X4, M, Y):
        """
        Encode the input data into latent variables.
        Args:
            A1, A2, X1, X2, X3, X4, M, Y (torch.Tensor): Input tensors.
        Returns:
            mu (torch.Tensor): Mean of the latent variable.
            logvar (torch.Tensor): Log variance of the latent variable.
        """
        # Concatenate all inputs into a single tensor
        x = torch.cat([A1, A2, X1, X2, X3, X4, M, Y], dim=1)
        stats = self.encoder(x)
        # Split the output into mean and log variance
        mu = stats[:, :self.z_dim]
        logvar = stats[:, self.z_dim:]
        return mu, logvar

    def reparameterize(self, mu, logvar):
        """
        Reparameterization trick to sample from the latent variable distribution.
        Args:
            mu (torch.Tensor): Mean of the latent variable.
            logvar (torch.Tensor): Log variance of the latent variable.
        Returns:
            z (torch.Tensor): Sampled latent variable.
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z, A1, A2, X1, X2, X3, X4, M):
        """
        Decode the latent variable into outputs.
        Args:
            z (torch.Tensor): Latent variable.
            A1, A2, X1, X2, X3, X4, M (torch.Tensor): Input tensors.
        Returns:
            dict: Dictionary containing logits for A1, A2, X1, X2, X3, M, X4, and Y.
        """
        # Logits for A1 and A2
        A1_logits = self.p_A1(z)
        A2_logits = self.p_A2(z)
        
        # Logits for X1, X2, X3, M, X4
        X1_logits = self.p_X1(torch.cat([z, A1], dim=1))
        X2_logits = self.p_X2(torch.cat([z, A1], dim=1))
        
        X3_logits = self.p_X3(torch.cat([z, A2], dim=1))
        M_logits  = self.p_M(torch.cat([z, A2], dim=1))
        
        X4_logits = self.p_X4(torch.cat([z, M.float()], dim=1))
        
        # Concatenate all inputs for Y
        y_input = torch.cat([z, A1, A2, X1, X2, X3, X4], dim=1)
        Y_logits = self.p_Y(y_input)
        
        return {
            'A1_logits': A1_logits,
            'A2_logits': A2_logits,
            'X1_logits': X1_logits,
            'X2_logits': X2_logits,
            'X3_logits': X3_logits,
            'M_logits': M_logits,
            'X4_logits': X4_logits,
            'Y_logits': Y_logits
        }

    def forward(self, A1, A2, X1, X2, X3, X4, M, Y):
        """
        Forward pass through the model.
        Args:
            A1, A2, X1, X2, X3, X4, M, Y (torch.Tensor): Input tensors.
        Returns:
            outputs (dict): Dictionary containing logits for A1, A2, X1, X2, X3, M, X4, and Y.
            mu (torch.Tensor): Mean of the latent variable.
            logvar (torch.Tensor): Log variance of the latent variable.
        """
        # Encode the inputs to get mu and logvar
        mu, logvar = self.encode(A1, A2, X1, X2, X3, X4, M, Y)
        # Reparameterize to get z
        z = self.reparameterize(mu, logvar)
        # Decode z to get outputs
        outputs = self.decode(z, A1, A2, X1, X2, X3, X4, M)
        return outputs, mu, logvar

def train_cevae_gt():
    """
    Train the CEVAE model on the dataset.
    Returns:
        model (AdaptedCEVAE): The trained CEVAE model.
    """
    # Load data
    df = pd.read_csv('data/data_train.csv')
    # Prepare tensors
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure all tensors are 2D by unsqueezing
    A1 = torch.tensor(df['A1'].values, dtype=torch.float32).unsqueeze(1).to(device)
    A2 = torch.tensor(df['A2'].values, dtype=torch.float32).unsqueeze(1).to(device)
    X1 = torch.tensor(df['X1'].values, dtype=torch.float32).unsqueeze(1).to(device)
    X2 = torch.tensor(df['X2'].values, dtype=torch.long).unsqueeze(1).to(device)
    X3 = torch.tensor(df['X3'].values, dtype=torch.float32).unsqueeze(1).to(device)
    X4 = torch.tensor(df['X4'].values, dtype=torch.long).unsqueeze(1).to(device)
    M = torch.tensor(df['M'].values, dtype=torch.long).unsqueeze(1).to(device)
    Y = torch.tensor(df['Y'].values, dtype=torch.float32).unsqueeze(1).to(device)

    # Create DataLoader
    dataset = TensorDataset(A1, A2, X1, X2, X3, X4, M, Y)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    # Model and optimizer
    model = AdaptedCEVAE_gt(z_dim=20).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # Loss function
    # Using BCE for binary and CrossEntropy for categorical outputs
    bce_loss = nn.BCEWithLogitsLoss()
    ce_loss = nn.CrossEntropyLoss()

    def loss_fn(outputs, A1, A2, X1, X2, X3, X4, M, Y, mu, logvar):
        """
        Compute the loss for the CEVAE model.
        Args:
            outputs (dict): Model outputs containing logits.
            A1, A2, X1, X2, X3, X4, M, Y (torch.Tensor): Ground truth tensors.
            mu (torch.Tensor): Mean of the latent variable.
            logvar (torch.Tensor): Log variance of the latent variable.
        Returns:
            total_loss (torch.Tensor): Total loss value.
            losses (dict): Dictionary containing individual loss components.
        """
        # Compute losses for each output
        loss_A1 = bce_loss(outputs['A1_logits'], A1)
        loss_A2 = bce_loss(outputs['A2_logits'], A2)
        loss_X1 = bce_loss(outputs['X1_logits'], X1)
        loss_X3 = bce_loss(outputs['X3_logits'], X3)
        loss_Y  = bce_loss(outputs['Y_logits'], Y)

        loss_X2 = ce_loss(outputs['X2_logits'], X2.squeeze(1))
        loss_M  = ce_loss(outputs['M_logits'], M.squeeze(1))
        loss_X4 = ce_loss(outputs['X4_logits'], X4.squeeze(1))

        # KL divergence loss
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / A1.size(0)

        # Total loss
        total_loss = loss_A1 + loss_A2 + loss_X1 + loss_X2 + loss_X3 + loss_M + loss_X4 + loss_Y + kl

        return total_loss, {
            'A1': loss_A1.item(), 'A2': loss_A2.item(), 'X1': loss_X1.item(), 'X2': loss_X2.item(),
            'X3': loss_X3.item(), 'M': loss_M.item(), 'X4': loss_X4.item(), 'Y': loss_Y.item(), 'KL': kl.item()
        }

    # Training loop
    n_epochs = 50
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0
        losses_agg = {key: 0 for key in ['A1', 'A2', 'X1', 'X2', 'X3', 'M', 'X4', 'Y', 'KL']}
        for A1_b, A2_b, X1_b, X2_b, X3_b, X4_b, M_b, Y_b in loader:
            optimizer.zero_grad()
            outputs, mu, logvar = model(A1_b, A2_b, X1_b, X2_b, X3_b, X4_b, M_b, Y_b)
            loss, losses = loss_fn(outputs, A1_b, A2_b, X1_b, X2_b, X3_b, X4_b, M_b, Y_b, mu, logvar)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            for k in losses.keys():
                losses_agg[k] += losses[k]
        losses_avg = {k: v / len(loader) for k, v in losses_agg.items()}
        print(f"Epoch {epoch+1}/{n_epochs} - Total Loss: {total_loss/len(loader):.4f}, " +
              ", ".join([f"{k}: {v:.4f}" for k, v in losses_avg.items()]))
        
    # Save the trained model
    torch.save(model.state_dict(), 'results\\FairTrade\\cevae_model_gt.pth')

    return model

def generate_training_data_gt(model, num_samples=80000, device='cpu'):
    """
    Generate synthetic training data using the trained CEVAE model.
    Args:
        model (AdaptedCEVAE): The trained CEVAE model.
        num_samples (int): Number of samples to generate.
        device (str): Device to run the model on ('cpu' or 'cuda').
    Returns:
        df (pd.DataFrame): DataFrame containing the generated data.
    """
    # Ensure the model is in evaluation mode
    model.eval()

    z_dim = model.z_dim
    with torch.no_grad():
        # Generate random latent variables
        z = torch.randn(num_samples, z_dim).to(device)
        # Generate synthetic data from the model
        A1_logits = model.p_A1(z)
        A1 = torch.sigmoid(A1_logits).bernoulli()

        A2_logits = model.p_A2(z)
        A2 = torch.sigmoid(A2_logits).bernoulli()

        X1_logits = model.p_X1(torch.cat([z, A1], dim=1))
        X1 = torch.sigmoid(X1_logits).bernoulli()

        X2_logits = model.p_X2(torch.cat([z, A1], dim=1))
        X2 = torch.argmax(X2_logits, dim=1, keepdim=True)

        X3_logits = model.p_X3(torch.cat([z, A2], dim=1))
        X3 = torch.sigmoid(X3_logits).bernoulli()

        M_logits = model.p_M(torch.cat([z, A2], dim=1))
        M = torch.argmax(M_logits, dim=1, keepdim=True)

        X4_logits = model.p_X4(torch.cat([z, M.float()], dim=1))
        X4 = torch.argmax(X4_logits, dim=1, keepdim=True)

        y_input = torch.cat([z, A1, A2, X1, X2.float(), X3, X4.float()], dim=1)
        Y_logits = model.p_Y(y_input)
        Y = torch.sigmoid(Y_logits).bernoulli()

        df = pd.DataFrame({
            'A1': A1.cpu().numpy().flatten(),
            'A2': A2.cpu().numpy().flatten(),
            'X1': X1.cpu().numpy().flatten(),
            'X2': X2.cpu().numpy().flatten(),
            'X3': X3.cpu().numpy().flatten(),
            'X4': X4.cpu().numpy().flatten(),
            'M': M.cpu().numpy().flatten(),
            'Y': Y.cpu().numpy().flatten(),
        })

        # Save the generated data to a CSV file
        df.to_csv('results\\FairTrade\\generated_df_train_CEVAE_gt.csv', index=False)

        return df