import { app } from "../../scripts/app.js";
import { syncPromptMediaInputs } from "./remote_sockets.js";
import { refreshRemoteChoiceOptions } from "./remote_choices.js";
import { openPromptProfileManager } from "./remote_profile_dialog.js";
export const PROFILE_MANAGER_OPTION = "프로필 관리…";
const managerOptions = new Set([PROFILE_MANAGER_OPTION, "Manage profiles..."]);


/** 서버 종류: OpenAI 호환이면 선택지가 모델, 아니면 RemoteWorker 프로필. */
export function promptServerKind(payload) {
    return payload?.kind === "openai" ? "openai" : "remoteworker";
}

export function normalizePromptProfiles(payload) {
    const profiles = payload?.profiles;
    if (!Array.isArray(profiles)) throw new Error("원격 프로필 목록이 없습니다");
    if (promptServerKind(payload) === "openai") return normalizeModels(profiles);
    const ids = new Set();
    return profiles.map((profile) => {
        if (!profile || typeof profile !== "object" || Array.isArray(profile)) throw new Error("원격 프로필 형식이 올바르지 않습니다");
        const { id, description, accepted_media: acceptedMedia } = profile;
        if (typeof id !== "string" || !/^[a-z0-9][a-z0-9-]{0,63}$/.test(id) || ids.has(id)) {
            throw new Error("원격 프로필 id가 올바르지 않습니다");
        }
        if (typeof description !== "string" || !description.trim()) throw new Error("원격 프로필 설명이 없습니다");
        if (!Array.isArray(acceptedMedia) || !acceptedMedia.length || acceptedMedia.some((item) => item !== "image" && item !== "video")) {
            throw new Error("원격 프로필 미디어 계약이 올바르지 않습니다");
        }
        ids.add(id);
        return { ...profile, id, description: description.trim(), accepted_media: [...new Set(acceptedMedia)] };
    });
}

// 모델 이름 규칙은 서버(openai_compat.is_model_id)가 걸러 보낸다. 여기서는 모양과 중복만 본다.
function normalizeModels(models) {
    const ids = new Set();
    return models.filter((model) => {
        if (typeof model?.id !== "string" || !model.id || ids.has(model.id)) return false;
        ids.add(model.id);
        return true;
    }).map((model) => ({ id: model.id, description: String(model.description || "OpenAI 호환 모델"), accepted_media: [] }));
}

function setWidgetHidden(widget, hidden) {
    if (!widget) return;
    widget.hidden = hidden;
    widget.options = { ...(widget.options || {}), hidden };
}

/** 선택 칸 이름과 RemoteWorker 전용 칸(프로필 상세)을 서버 종류에 맞춘다. */
export function applyPromptServerKind(node, kind) {
    node._remotePromptKind = kind;
    const widget = node.widgets?.find((item) => item.name === "profile_id");
    if (widget) {
        widget.label = kind === "openai" ? "모델" : "프로필";
        // 칸이 입력 소켓도 가지면(서브그래프 등) 그 이름도 같이 바꾼다.
        const socket = node.inputs?.find((input) => input.widget?.name === "profile_id");
        if (socket) socket.label = widget.label;
        widget.options = { ...(widget.options || {}), tooltip: kind === "openai" ? "서버가 제공하는 모델" : "서버에 등록된 프로필" };
    }
    setWidgetHidden(node._remotePromptDescriptionButton, kind === "openai");
    // 지시문 칸은 OpenAI 호환 서버에서만 뜻이 있다(RemoteWorker는 프로필이 지시문을 가진다).
    const instructions = node.widgets?.find((item) => item.name === "system_prompt");
    setWidgetHidden(instructions, kind !== "openai");
    if (instructions) instructions.options.placeholder = "비우면 기본 지시문 사용";
    node.setSize?.([node.size?.[0] ?? 0, (node.computeSize?.() || node.size)[1]]);
}

export function updateProfileDescription(node) {
    const profileWidget = node.widgets?.find((widget) => widget.name === "profile_id");
    const descriptionButton = node._remotePromptDescriptionButton;
    if (!profileWidget || !descriptionButton) return;
    const serverUrl = node.widgets?.find((widget) => widget.name === "server_url")?.value;
    const profile = node._remotePromptProfilesServerUrl === undefined || node._remotePromptProfilesServerUrl === serverUrl
        ? (node._remotePromptProfiles || []).find((item) => item.id === profileWidget.value) : null;
    const description = profile?.description;
    const fullDescription = description || "프로필 선택·설정 확인";
    descriptionButton.name = "프로필 상세";
    descriptionButton.options = { ...(descriptionButton.options || {}), tooltip: fullDescription };
    descriptionButton.callback = () => openPromptProfileManager(node, {
        normalize: normalizePromptProfiles, apply: applyPromptProfiles,
    }, { details: true });
    app.graph?.setDirtyCanvas?.(true, true);
}

export function removeObsoletePromptManagerInput(node) {
    const obsoleteWidgetNames = new Set(["profile_manager", "⚙ 프로필 관리"]);
    for (let index = (node.widgets?.length || 0) - 1; index >= 0; index -= 1) {
        if (!obsoleteWidgetNames.has(node.widgets[index]?.name)) continue;
        if (typeof node.removeWidget === "function") node.removeWidget(index);
        else node.widgets.splice(index, 1);
    }
    for (let index = (node.inputs?.length || 0) - 1; index >= 0; index -= 1) {
        if (node.inputs[index]?.name !== "profile_manager") continue;
        if (typeof node.removeInput === "function") node.removeInput(index);
        else node.inputs.splice(index, 1);
    }
    if (node.properties && Object.hasOwn(node.properties, "profile_manager")) {
        delete node.properties.profile_manager;
    }
}

export function applyPromptProfiles(node, payload) {
    const profiles = normalizePromptProfiles(payload);
    const kind = promptServerKind(payload);
    removeObsoletePromptManagerInput(node);
    const widget = node.widgets?.find((item) => item.name === "profile_id");
    if (!widget) throw new Error("profile_id 위젯을 찾을 수 없습니다");
    const ids = profiles.map((profile) => profile.id);
    if (managerOptions.has(widget.value)) widget.value = "";
    if (kind === "openai") {
        if (!ids.includes(widget.value) && ids.length) {
            // 제공자 접두가 빠진 이름은 같은 모델로 잇는다. 이 서버에서 고른 적 없는 값(다른 종류의 프로필)은 첫 모델로.
            const sameModel = ids.find((id) => typeof widget.value === "string" && widget.value && id.endsWith(`/${widget.value}`));
            const chosenHere = node.properties?.prompt_server_kind === "openai" && typeof widget.value === "string" && widget.value;
            if (sameModel || !chosenHere) {
                widget.value = sameModel || ids[0];
                widget.callback?.(widget.value);
            }
        }
        if (typeof widget.value === "string" && widget.value && !ids.includes(widget.value)) ids.unshift(widget.value);
        widget.options = { ...(widget.options || {}), values: ids };
    } else {
        if (typeof widget.value === "string" && !ids.includes(widget.value)) ids.unshift(widget.value);
        widget.options = { ...(widget.options || {}), values: [...ids, PROFILE_MANAGER_OPTION] };
    }
    node._remotePromptProfiles = profiles;
    node._remotePromptProfilesServerUrl = node.widgets?.find((item) => item.name === "server_url")?.value;
    setupPromptProfileManagerShortcut(node);
    applyPromptServerKind(node, kind);
    node.properties = { ...(node.properties || {}), prompt_server_kind: kind };
    updateProfileDescription(node);
    // A persisted node may predate the dynamic-media feature.  Refreshing its
    // profile data must materialize the first supported socket too; waiting
    // for a profile-widget change leaves that existing node empty.
    syncPromptMediaInputs(node);
    return profiles.length;
}

export function applyPromptProfilesToVueDefs(definitions, payload) {
    const profiles = normalizePromptProfiles(payload);
    const ids = profiles.map((profile) => profile.id);
    for (const definition of definitions || []) {
        if (definition?.name !== "RemotePromptEnhancer") continue;
        const profileSpec = definition.input?.required?.profile_id;
        if (!Array.isArray(profileSpec) || !Array.isArray(profileSpec[0])) continue;
        const values = [...ids];
        const savedDefault = profileSpec[1]?.default;
        if (typeof savedDefault === "string" && /^[a-z0-9][a-z0-9-]{0,63}$/.test(savedDefault) && !values.includes(savedDefault)) values.unshift(savedDefault);
        profileSpec[0].splice(0, profileSpec[0].length, ...values);
        if (profileSpec[1] && typeof profileSpec[1] === "object") {
            profileSpec[1].tooltip = profiles.length ? "프로필 선택" : "등록된 프로필 없음";
        }
    }
    return profiles.length;
}

export async function refreshPromptProfiles(node, button) {
    return refreshRemoteChoiceOptions(node, button, {
        loadingKey: "_remotePromptProfilesLoading",
        path: "/remote-prompt-enhancer/profile-options",
        missingSettingsLabel: "서버 설정 필요",
        loadingLabel: "조회 중…",
        serverChangedLabel: "서버 변경됨 · 다시 조회",
        successLabel: (count) => {
            const noun = node._remotePromptKind === "openai" ? "모델" : "프로필";
            return count ? `${noun} ${count}개 · 새로고침` : `${noun} 없음 · 다시 조회`;
        },
        failureLabel: () => "연결 안 됨 · 다시 조회",
        // 서버가 이미 고칠 방법을 적어 보낸다.
        failureHint: "",
        warningPrefix: "[Remote Prompt Enhancer] profile lookup failed",
        apply: applyPromptProfiles,
    });
}

export function setupPromptProfileManagerShortcut(node) {
    const widget = node.widgets?.find((item) => item.name === "profile_id");
    if (!widget || widget._remotePromptProfileManagerShortcut) return;
    const previousCallback = widget.callback;
    let selectedProfileId = managerOptions.has(widget.value) ? "" : (widget.value || "");
    widget.callback = function (value, ...args) {
        if (!managerOptions.has(value)) {
            selectedProfileId = value || "";
            return previousCallback?.call(this, value, ...args);
        }
        widget.value = selectedProfileId;
        queueMicrotask(() => openPromptProfileManager(node, { normalize: normalizePromptProfiles, apply: applyPromptProfiles }));
        app.graph?.setDirtyCanvas?.(true, true);
        return undefined;
    };
    widget._remotePromptProfileManagerShortcut = true;
}
