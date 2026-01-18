#!/usr/bin/env python3
"""
BBB-PINN Visualization Module
=============================
Publication-quality visualization tools for BBB-PINN results.

Follows Nature journal style guidelines:
- Arial font family
- Soft pastel color palette
- Clean, minimal design
- High resolution output
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from typing import Dict, List, Optional, Tuple, Any
import logging

logger = logging.getLogger(__name__)

# Nature-style color palette (soft pastels)
NATURE_COLORS = {
    'blue': '#5DADE2',
    'green': '#58D68D',
    'orange': '#F5B041',
    'purple': '#AF7AC5',
    'red': '#EC7063',
    'gray': '#85929E',
    'teal': '#48C9B0',
    'pink': '#F1948A'
}

# Color palette as list
COLOR_PALETTE = list(NATURE_COLORS.values())


def set_nature_style():
    """Set matplotlib style to match Nature journal guidelines."""
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 9,
        'figure.titlesize': 14,
        'axes.linewidth': 0.8,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'xtick.major.width': 0.8,
        'ytick.major.width': 0.8,
        'lines.linewidth': 1.5,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.1
    })


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5)
) -> plt.Figure:
    """
    Plot training history (loss and R² curves).
    
    Args:
        history: Dictionary with training history
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_nature_style()
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    epochs = range(1, len(history['train_loss']) + 1)
    
    # Loss plot
    ax1 = axes[0]
    ax1.plot(epochs, history['train_loss'], color=NATURE_COLORS['blue'], 
             label='Training', linewidth=2)
    ax1.plot(epochs, history['val_loss'], color=NATURE_COLORS['orange'], 
             label='Validation', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('Training and Validation Loss')
    ax1.legend(frameon=False)
    ax1.set_xlim(1, len(epochs))
    
    # R² plot
    ax2 = axes[1]
    ax2.plot(epochs, history['train_r2'], color=NATURE_COLORS['blue'], 
             label='Training', linewidth=2)
    ax2.plot(epochs, history['val_r2'], color=NATURE_COLORS['orange'], 
             label='Validation', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('R² Score')
    ax2.set_title('Training and Validation R²')
    ax2.legend(frameon=False)
    ax2.set_xlim(1, len(epochs))
    ax2.set_ylim(0, 1)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
        logger.info(f"Saved training history plot to {save_path}")
    
    return fig


def plot_prediction_scatter(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (6, 6),
    title: str = 'Predicted vs Observed'
) -> plt.Figure:
    """
    Plot predicted vs observed scatter plot with regression line.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        save_path: Path to save figure
        figsize: Figure size
        title: Plot title
        
    Returns:
        Matplotlib figure
    """
    set_nature_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    # Scatter plot
    ax.scatter(y_true, y_pred, c=NATURE_COLORS['blue'], alpha=0.6, 
               s=30, edgecolors='white', linewidth=0.5)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', 
            linewidth=1, alpha=0.5, label='Perfect prediction')
    
    # Regression line
    z = np.polyfit(y_true.flatten(), y_pred.flatten(), 1)
    p = np.poly1d(z)
    x_line = np.linspace(min_val, max_val, 100)
    ax.plot(x_line, p(x_line), color=NATURE_COLORS['red'], 
            linewidth=2, label='Regression line')
    
    # Calculate R²
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    
    # Add R² annotation
    ax.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax.transAxes,
            fontsize=12, fontweight='bold', verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    ax.set_xlabel('Observed BBB Penetration')
    ax.set_ylabel('Predicted BBB Penetration')
    ax.set_title(title)
    ax.legend(frameon=False, loc='lower right')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
        logger.info(f"Saved prediction scatter plot to {save_path}")
    
    return fig


def plot_feature_importance(
    importance: Dict[str, float],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6),
    top_n: int = 15
) -> plt.Figure:
    """
    Plot feature importance bar chart.
    
    Args:
        importance: Dictionary of feature names to importance scores
        save_path: Path to save figure
        figsize: Figure size
        top_n: Number of top features to show
        
    Returns:
        Matplotlib figure
    """
    set_nature_style()
    
    # Sort and select top features
    sorted_importance = sorted(importance.items(), key=lambda x: -x[1])[:top_n]
    features, scores = zip(*sorted_importance)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    y_pos = np.arange(len(features))
    colors = [COLOR_PALETTE[i % len(COLOR_PALETTE)] for i in range(len(features))]
    
    bars = ax.barh(y_pos, scores, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features)
    ax.invert_yaxis()
    ax.set_xlabel('Importance Score')
    ax.set_title('Feature Importance')
    
    # Add value labels
    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                f'{score:.3f}', va='center', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
        logger.info(f"Saved feature importance plot to {save_path}")
    
    return fig


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Plot model comparison bar chart.
    
    Args:
        results: Dictionary of model names to metrics
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_nature_style()
    
    models = list(results.keys())
    metrics = ['r2', 'rmse', 'mae']
    metric_labels = ['R²', 'RMSE', 'MAE']
    
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    for ax, metric, label in zip(axes, metrics, metric_labels):
        values = [results[model].get(metric, 0) for model in models]
        
        x_pos = np.arange(len(models))
        colors = [COLOR_PALETTE[i % len(COLOR_PALETTE)] for i in range(len(models))]
        
        bars = ax.bar(x_pos, values, color=colors, edgecolor='white', linewidth=0.5)
        
        ax.set_xticks(x_pos)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.set_ylabel(label)
        ax.set_title(label)
        
        # Add value labels
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                    f'{value:.3f}', ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
        logger.info(f"Saved model comparison plot to {save_path}")
    
    return fig


def plot_residuals(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (12, 5)
) -> plt.Figure:
    """
    Plot residual analysis.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_nature_style()
    
    residuals = y_true.flatten() - y_pred.flatten()
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Residuals vs predicted
    ax1 = axes[0]
    ax1.scatter(y_pred, residuals, c=NATURE_COLORS['blue'], alpha=0.6,
                s=30, edgecolors='white', linewidth=0.5)
    ax1.axhline(y=0, color='k', linestyle='--', linewidth=1)
    ax1.set_xlabel('Predicted Values')
    ax1.set_ylabel('Residuals')
    ax1.set_title('Residuals vs Predicted')
    
    # Residual distribution
    ax2 = axes[1]
    ax2.hist(residuals, bins=30, color=NATURE_COLORS['blue'], 
             edgecolor='white', alpha=0.8)
    ax2.axvline(x=0, color='k', linestyle='--', linewidth=1)
    ax2.set_xlabel('Residuals')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Residual Distribution')
    
    # Add statistics
    mean_res = np.mean(residuals)
    std_res = np.std(residuals)
    ax2.text(0.95, 0.95, f'Mean: {mean_res:.4f}\nStd: {std_res:.4f}',
             transform=ax2.transAxes, fontsize=10, verticalalignment='top',
             horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
        logger.info(f"Saved residual plot to {save_path}")
    
    return fig


def plot_loss_components(
    history: Dict[str, List[Dict[str, float]]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 6)
) -> plt.Figure:
    """
    Plot loss component breakdown over training.
    
    Args:
        history: Dictionary with loss components history
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_nature_style()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    epochs = range(1, len(history['loss_components']) + 1)
    
    data_loss = [c['data'] for c in history['loss_components']]
    physics_loss = [c['physics'] for c in history['loss_components']]
    boundary_loss = [c['boundary'] for c in history['loss_components']]
    
    ax.stackplot(epochs, data_loss, physics_loss, boundary_loss,
                 labels=['Data Loss', 'Physics Loss', 'Boundary Loss'],
                 colors=[NATURE_COLORS['blue'], NATURE_COLORS['green'], 
                        NATURE_COLORS['orange']],
                 alpha=0.8)
    
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_title('Loss Components Over Training')
    ax.legend(frameon=False, loc='upper right')
    ax.set_xlim(1, len(epochs))
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
        logger.info(f"Saved loss components plot to {save_path}")
    
    return fig


def create_summary_figure(
    history: Dict[str, List[float]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    importance: Dict[str, float],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (16, 12)
) -> plt.Figure:
    """
    Create comprehensive summary figure with multiple panels.
    
    Args:
        history: Training history
        y_true: True values
        y_pred: Predicted values
        importance: Feature importance
        save_path: Path to save figure
        figsize: Figure size
        
    Returns:
        Matplotlib figure
    """
    set_nature_style()
    
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 3, figure=fig, hspace=0.3, wspace=0.3)
    
    # Panel a: Training loss
    ax1 = fig.add_subplot(gs[0, 0])
    epochs = range(1, len(history['train_loss']) + 1)
    ax1.plot(epochs, history['train_loss'], color=NATURE_COLORS['blue'], 
             label='Train', linewidth=2)
    ax1.plot(epochs, history['val_loss'], color=NATURE_COLORS['orange'], 
             label='Val', linewidth=2)
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.set_title('a', fontweight='bold', loc='left')
    ax1.legend(frameon=False)
    
    # Panel b: R² curves
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, history['train_r2'], color=NATURE_COLORS['blue'], 
             label='Train', linewidth=2)
    ax2.plot(epochs, history['val_r2'], color=NATURE_COLORS['orange'], 
             label='Val', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('R²')
    ax2.set_title('b', fontweight='bold', loc='left')
    ax2.legend(frameon=False)
    ax2.set_ylim(0, 1)
    
    # Panel c: Prediction scatter
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.scatter(y_true, y_pred, c=NATURE_COLORS['blue'], alpha=0.6, s=20)
    min_val, max_val = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax3.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / ss_tot)
    ax3.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax3.transAxes,
             fontsize=10, fontweight='bold', va='top')
    ax3.set_xlabel('Observed')
    ax3.set_ylabel('Predicted')
    ax3.set_title('c', fontweight='bold', loc='left')
    
    # Panel d: Feature importance
    ax4 = fig.add_subplot(gs[1, 0:2])
    sorted_imp = sorted(importance.items(), key=lambda x: -x[1])[:10]
    features, scores = zip(*sorted_imp)
    y_pos = np.arange(len(features))
    ax4.barh(y_pos, scores, color=NATURE_COLORS['green'], edgecolor='white')
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels(features)
    ax4.invert_yaxis()
    ax4.set_xlabel('Importance')
    ax4.set_title('d', fontweight='bold', loc='left')
    
    # Panel e: Residuals
    ax5 = fig.add_subplot(gs[1, 2])
    residuals = y_true.flatten() - y_pred.flatten()
    ax5.hist(residuals, bins=30, color=NATURE_COLORS['purple'], 
             edgecolor='white', alpha=0.8)
    ax5.axvline(x=0, color='k', linestyle='--', linewidth=1)
    ax5.set_xlabel('Residuals')
    ax5.set_ylabel('Frequency')
    ax5.set_title('e', fontweight='bold', loc='left')
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path)
        logger.info(f"Saved summary figure to {save_path}")
    
    return fig


if __name__ == "__main__":
    # Test visualization
    logging.basicConfig(level=logging.INFO)
    
    # Generate dummy data
    np.random.seed(42)
    
    history = {
        'train_loss': np.exp(-np.linspace(0, 3, 100)).tolist(),
        'val_loss': (np.exp(-np.linspace(0, 2.5, 100)) + 0.05 * np.random.randn(100)).tolist(),
        'train_r2': (1 - np.exp(-np.linspace(0, 3, 100))).tolist(),
        'val_r2': (1 - np.exp(-np.linspace(0, 2.5, 100)) - 0.05 * np.random.randn(100)).tolist()
    }
    
    y_true = np.random.rand(100, 1)
    y_pred = y_true + 0.1 * np.random.randn(100, 1)
    
    importance = {f'Feature_{i}': np.random.rand() for i in range(15)}
    
    # Test plots
    plot_training_history(history, 'test_history.png')
    plot_prediction_scatter(y_true, y_pred, 'test_scatter.png')
    plot_feature_importance(importance, 'test_importance.png')
    
    print("Visualization tests completed!")
