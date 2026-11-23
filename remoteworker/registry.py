"""ComfyUI node exports and explicit route registration."""

from . import model_lifecycle
from .conditioning import service as conditioning
from .integration import artifact_io, discovery_routes, profile_routes, vae_selector
from .minimax import image_to_video, reference
from .moss import service as moss
from .prompt import service as prompt
from .qwen import service as qwen
from .qwen import worker as qwen_worker
from .vae import combine_node, shared_tensor, shared_video
from .vae import routes as vae_routes
from .vae import service as vae_service
from .vae import worker as vae_worker

NODE_MODULES = (
    artifact_io,
    conditioning,
    reference,
    image_to_video,
    prompt,
    vae_selector,
    model_lifecycle,
    qwen_worker,
    qwen,
    moss,
    vae_service,
    vae_worker,
    shared_video,
    combine_node,
    shared_tensor,
)


def collect_nodes(modules):
    classes, labels = {}, {}
    for module in modules:
        node_classes = module.NODE_CLASS_MAPPINGS
        node_labels = module.NODE_DISPLAY_NAME_MAPPINGS
        duplicates = classes.keys() & node_classes.keys()
        if duplicates:
            raise ValueError(f"Duplicate ComfyUI node IDs: {sorted(duplicates)}")
        if node_classes.keys() != node_labels.keys():
            raise ValueError(f"Node display names do not match registered IDs in {module.__name__}")
        classes.update(node_classes)
        labels.update(node_labels)
    return classes, labels


NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS = collect_nodes(NODE_MODULES)


def register_routes():
    model_lifecycle.install()
    discovery_routes.register_routes()
    profile_routes.register_routes()
    vae_routes.register_routes()
    try:
        from .preparation.integration import register

        register(NODE_CLASS_MAPPINGS)
        from .pipeline import install

        install()
    except ImportError:
        import logging

        logging.getLogger(__name__).exception("Remote preparation unavailable")
