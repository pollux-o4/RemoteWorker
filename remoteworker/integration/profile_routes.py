"""peer-owned CRUD route for remote prompt-enhancer profiles.

The browser always calls the caller same-origin proxy for discovery.  Graph nodes
call this peer route directly, so a client cannot mutate another runtime's
registry merely by changing local UI state.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from .. import _native
from ..core.transport import RemoteHttpError
from ..prompt.openai_compat import list_models
from ..prompt.profiles import PromptEnhancerProfileStore, validate_profile_payload
from ..prompt.transport import PromptComfyApi

PROFILES_ROUTE_PATH = "/remote-prompt-enhancer/profiles"
PROFILE_OPTIONS_PROXY_ROUTE_PATH = "/remote-prompt-enhancer/profile-options"
PROFILE_MANAGE_PROXY_ROUTE_PATH = "/remote-prompt-enhancer/profiles/manage"


def _error(code: str, message: str) -> dict[str, dict[str, str]]:
    return {"error": {"code": code, "message": message}}


def _public_profiles(
    store: PromptEnhancerProfileStore,
) -> dict[str, list[dict[str, Any]]]:
    return {"profiles": [profile.as_public_dict() for profile in store.list()]}


def _validate_local_profile_availability(profile: Any) -> None:
    """On peer, reject registrations that cannot be loaded by its current CLIPLoader."""
    try:
        import folder_paths
        import nodes
    except ImportError:  # Standalone unit tests have no ComfyUI runtime.
        return
    available_names = folder_paths.get_filename_list("text_encoders")
    available_types = nodes.CLIPLoader.INPUT_TYPES()["required"]["type"][0]
    available_devices = nodes.CLIPLoader.INPUT_TYPES()["optional"]["device"][0]
    return _native.validate_available_profile(profile, available_names, available_types, available_devices)


def create_profiles_handler(
    store_factory: Callable[[], PromptEnhancerProfileStore] = PromptEnhancerProfileStore,
    json_response: Callable[..., Any] | None = None,
) -> Callable[[Any], Any]:
    """Create GET/list and POST/upsert-or-delete handler with injectable storage."""

    def respond(payload: Any, *, status: int = 200) -> Any:
        if json_response is not None:
            return json_response(payload, status=status)
        from aiohttp import web

        return web.json_response(payload, status=status)

    async def profiles(request: Any) -> Any:
        try:
            store = store_factory()
            if request.method == "GET":
                return respond(await asyncio.to_thread(_public_profiles, store))
            payload = await request.json()
            action = _native.profile_action(payload)
            if action == "upsert":
                profile = validate_profile_payload(payload["profile"])
                _validate_local_profile_availability(profile)
                stored = await asyncio.to_thread(store.upsert, profile.as_public_dict())
                return respond({"profile": stored.as_public_dict()})
            if action == "delete":
                deleted = await asyncio.to_thread(store.delete, payload["profile_id"])
                return respond({"deleted": deleted})
            raise ValueError("request action must be upsert with profile or delete with profile_id")
        except (OSError, RuntimeError, ValueError) as exc:
            return respond(_error("invalid_request", str(exc)), status=400)

    return profiles


def _split_api_key(payload: Any) -> tuple[Any, str]:
    """Separate the optional peer credential; Rust validates the rest of the proxy contract."""
    if not isinstance(payload, dict) or "api_key" not in payload:
        return payload, ""
    rest = dict(payload)
    key = rest.pop("api_key")
    if not isinstance(key, str):
        raise ValueError("api_key must be a string")
    return rest, key


def _validate_proxy_payload(payload: Any) -> tuple[str, int]:
    return _native.proxy_config(payload, profile=True)


def _model_option(model: dict[str, Any]) -> dict[str, Any]:
    """OpenAI 모델을 프로필 선택지 모양으로: 설명은 제공자, 미디어 참조는 받지 않음."""
    owner = model.get("owned_by")
    description = f"{owner} 모델" if isinstance(owner, str) and owner.strip() else "OpenAI 호환 모델"
    return {"id": model["id"].strip(), "description": description, "accepted_media": []}


def create_profile_options_proxy_handler(
    api_factory: Callable[[str, int], Any] = PromptComfyApi,
    json_response: Callable[..., Any] | None = None,
    models_lister: Callable[[str, str, float], Any] = list_models,
) -> Callable[[Any], Any]:
    """Expose peer profile descriptions to the caller-hosted frontend without CORS."""

    def respond(payload: Any, *, status: int = 200) -> Any:
        if json_response is not None:
            return json_response(payload, status=status)
        from aiohttp import web

        return web.json_response(payload, status=status)

    async def options(request: Any) -> Any:
        try:
            payload, api_key = _split_api_key(await request.json())
            server_url, timeout_seconds = _validate_proxy_payload(payload)
            # 판별은 짧게: 응답 없는 주소에서 "조회 중"이 오래 머물지 않게.
            found = await asyncio.to_thread(models_lister, server_url, api_key, min(timeout_seconds, 8))
            if found is not None:
                return respond({"kind": "openai", "profiles": [_model_option(model) for model in found[1]]})
            try:
                profiles = await asyncio.to_thread(api_factory(server_url, timeout_seconds, api_key).list_prompt_enhancer_profiles)
            except RemoteHttpError as exc:
                if exc.status != 404:
                    raise
                raise RuntimeError("이 주소에서 프롬프트 개선 서버를 찾지 못함. OpenAI 호환 서버 주소나 RemoteWorker의 ComfyUI 주소를 적으세요.") from exc
            normalized = [validate_profile_payload(profile).as_public_dict() for profile in profiles]
            return respond({"kind": "remoteworker", "profiles": normalized})
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            return respond(_error("upstream_failure", str(exc)), status=502)

    return options


def create_profile_manage_proxy_handler(
    api_factory: Callable[[str, int], Any] = PromptComfyApi,
    json_response: Callable[..., Any] | None = None,
) -> Callable[[Any], Any]:
    """Apply explicit profile CRUD from caller's same-origin management dialog."""

    def respond(payload: Any, *, status: int = 200) -> Any:
        if json_response is not None:
            return json_response(payload, status=status)
        from aiohttp import web

        return web.json_response(payload, status=status)

    async def manage(request: Any) -> Any:
        try:
            payload, api_key = _split_api_key(await request.json())
            server_url, timeout_seconds = _validate_proxy_payload(
                {
                    "server_url": payload.get("server_url") if isinstance(payload, dict) else None,
                    "timeout_seconds": payload.get("timeout_seconds") if isinstance(payload, dict) else None,
                }
            )
            action = _native.profile_action(payload, proxy=True)
            api = api_factory(server_url, timeout_seconds, api_key)
            if action == "upsert":
                profile = validate_profile_payload(payload["profile"])
                stored = await asyncio.to_thread(api.upsert_prompt_enhancer_profile, profile.as_public_dict())
                return respond({"profile": stored})
            if action == "delete":
                deleted = await asyncio.to_thread(api.delete_prompt_enhancer_profile, payload["profile_id"])
                return respond({"deleted": deleted})
            raise ValueError("request action must be upsert with profile or delete with profile_id")
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            return respond(_error("upstream_failure", str(exc)), status=502)

    return manage


def register_routes(prompt_server: Any | None = None) -> bool:
    if prompt_server is None:
        try:
            from server import PromptServer
        except ImportError:
            return False
        prompt_server = PromptServer
    prompt_server.instance.routes.get(PROFILES_ROUTE_PATH)(create_profiles_handler())
    if getattr(prompt_server, "instance", None) is None:
        return False
    prompt_server.instance.routes.post(PROFILES_ROUTE_PATH)(create_profiles_handler())
    prompt_server.instance.routes.post(PROFILE_OPTIONS_PROXY_ROUTE_PATH)(create_profile_options_proxy_handler())
    prompt_server.instance.routes.post(PROFILE_MANAGE_PROXY_ROUTE_PATH)(create_profile_manage_proxy_handler())
    return True


__all__ = [
    "PROFILES_ROUTE_PATH",
    "PROFILE_OPTIONS_PROXY_ROUTE_PATH",
    "PROFILE_MANAGE_PROXY_ROUTE_PATH",
    "create_profiles_handler",
    "create_profile_options_proxy_handler",
    "create_profile_manage_proxy_handler",
    "register_routes",
]
