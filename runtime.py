"""Application startup for the locally pinned Isaac Sim / Isaac Lab stack."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent


def launch(render=True):
    os.environ['OMNI_KIT_ACCEPT_EULA'] = 'YES'
    os.environ['LEISAAC_ASSETS_ROOT'] = str(ROOT / 'assets')
    from isaaclab.app import AppLauncher
    # Isaac Lab 2.3 enables Vulkan in its .kit experiences. Override the actual
    # setting (a --d3d12 flag alone does not disable it) on current Windows drivers.
    launcher = AppLauncher(headless=True, enable_cameras=render, device='cuda:0',
        kit_args='--/app/vulkan=false --/renderer/multiGpu/enabled=false --/crashreporter/enabled=false')
    return launcher.app
