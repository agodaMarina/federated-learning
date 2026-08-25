"""Verifie que l'image contient bien tout ce dont le projet a besoin."""


def test_torch_est_disponible_en_cpu():
    import torch

    assert torch.tensor([1.0]).sum().item() == 1.0


def test_flower_expose_l_api_de_simulation():
    from flwr.client import ClientApp
    from flwr.server import ServerApp
    from flwr.simulation import run_simulation

    assert ClientApp is not None
    assert ServerApp is not None
    assert run_simulation is not None


def test_mnist_est_present_dans_l_image():
    from torchvision import datasets

    jeu = datasets.MNIST(root="/data", train=True, download=False)
    assert len(jeu) == 60000
