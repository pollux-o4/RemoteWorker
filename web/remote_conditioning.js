import {restorePolicyDefaults} from './remote_policy_defaults.js';
import {discoverMiniMaxModelDefinitions, applyMiniMaxModelDefinitions} from './remote_model_definitions.js';
import { app } from "../../scripts/app.js";
import { fetchJson, refreshRemoteOptions, refreshRemoteVaeOptions } from "./remote_choices.js";
import { applyPromptProfiles, applyPromptProfilesToVueDefs, refreshPromptProfiles, updateProfileDescription, removeObsoletePromptManagerInput, setupPromptProfileManagerShortcut } from "./remote_profiles.js";
import { normalizeMiniMaxVaeInputs, syncMiniMaxReferenceInputs, syncPromptMediaInputs, ensureVisibleImageInput } from "./remote_sockets.js";
const REFRESH_LABEL = "CLIP 새로고침";
const VAE_REFRESH_LABEL = "VAE 새로고침";
const PROFILE_REFRESH_LABEL = "프로필 새로고침";
let startupPromptProfiles = null;

app.registerExtension({
    name: "RemoteConditioning.ClipLoaderOptions",
    async addCustomNodeDefs(definitions) {
        await discoverMiniMaxModelDefinitions(definitions);
        // Custom-node modules can load after `init` has already run.  This
        // hook is awaited while Comfy has the backend definitions in hand and
        // before either renderer registers them, so it is the reliable place
        // to resolve the initial Vue combo options.
        if (!definitions?.RemotePromptEnhancer) return;
        try {
            startupPromptProfiles = await fetchJson("/remote-prompt-enhancer/profile-options", {
                server_url: definitions.RemotePromptEnhancer.input.required.server_url[1].default,
                timeout_seconds: 5,
            });
            applyPromptProfilesToVueDefs(Object.values(definitions), startupPromptProfiles);
        } catch (error) {
            startupPromptProfiles = null;
            console.warn("[Remote Prompt Enhancer] definition profile lookup failed", error);
        }
    },
    beforeRegisterVueAppNodeDefs(definitions) {
        applyMiniMaxModelDefinitions(definitions);
        if (!startupPromptProfiles) return;
        try {
            applyPromptProfilesToVueDefs(definitions, startupPromptProfiles);
        } catch (error) {
            console.warn("[Remote Prompt Enhancer] Vue profile registration failed", error);
        }
    },
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== "RemoteConditioning" &&
            nodeData?.name !== "RemoteMiniMaxH3ReferenceEncode" &&
            nodeData?.name !== "RemoteMiniMaxH3ImageToVideo" &&
            nodeData?.name !== "RemotePromptEnhancer" &&
            nodeData?.name !== "RemoteVAESelector") return;

        const isPromptEnhancer = nodeData.name === "RemotePromptEnhancer";
        const isMiniMax = nodeData.name === "RemoteMiniMaxH3ReferenceEncode" || nodeData.name === "RemoteMiniMaxH3ImageToVideo";
        const isVaeSelector = nodeData.name === "RemoteVAESelector";
        const isMiniMaxReference = nodeData.name === "RemoteMiniMaxH3ReferenceEncode";
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        const onConfigure = nodeType.prototype.onConfigure;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const node = this;
            if (isPromptEnhancer) removeObsoletePromptManagerInput(node);
            if (isMiniMax) normalizeMiniMaxVaeInputs(node);
            let button = null;
            if (!isVaeSelector) {
                button = node.addWidget("button", isPromptEnhancer ? PROFILE_REFRESH_LABEL : REFRESH_LABEL, "", () => {
                    if (isPromptEnhancer) return refreshPromptProfiles(node, button);
                    return refreshRemoteOptions(node, button);
                }, { serialize: false });
                if (isPromptEnhancer) node._remotePromptRefreshButton = button;
            }
            let vaeButton = null;
            if (isMiniMax || isVaeSelector) {
                vaeButton = node.addWidget("button", VAE_REFRESH_LABEL, "", () => refreshRemoteVaeOptions(node, vaeButton), { serialize: false });
                vaeButton.options.tooltip = isVaeSelector ? "MiniMax 노드와 같은 서버의 VAE 선택" : "원격 VAE 목록 조회";
            }
            if (isPromptEnhancer) {
                setupPromptProfileManagerShortcut(node);
                const descriptionButton = node.addWidget("button", "프로필 상세", "", () => {}, { serialize: false });
                node._remotePromptDescriptionButton = descriptionButton;
                updateProfileDescription(node);
                // `addCustomNodeDefs` runs before either renderer creates its
                // node instance.  Carry that same verified profile payload
                // into the instance so the first media socket is visible
                // immediately; a manual refresh still replaces it for a
                // non-default peer endpoint.
                if (startupPromptProfiles) {
                    try {
                        applyPromptProfiles(node, startupPromptProfiles);
                    } catch (error) {
                        console.warn("[Remote Prompt Enhancer] initial profile application failed", error);
                    }
                }
                const profileWidget = node.widgets?.find((widget) => widget.name === "profile_id");
                if (profileWidget) {
                    const onProfileChanged = profileWidget.callback;
                    profileWidget.callback = function () {
                        const callbackResult = onProfileChanged?.apply(this, arguments);
                        updateProfileDescription(node);
                        queueMicrotask(() => syncPromptMediaInputs(node));
                        return callbackResult;
                    };
                }
                updateProfileDescription(node);
                const onResize = node.onResize;
                node.onResize = function () {
                    const result = onResize?.apply(this, arguments);
                    updateProfileDescription(node);
                    return result;
                };
                const onConnectionsChange = node.onConnectionsChange;
                node.onConnectionsChange = function () {
                    const callbackResult = onConnectionsChange?.apply(this, arguments);
                    queueMicrotask(() => syncPromptMediaInputs(node));
                    return callbackResult;
                };
                queueMicrotask(() => syncPromptMediaInputs(node));
                // 주소나 키를 고치면 목록을 알아서 다시 읽는다(새로고침 버튼을 찾지 않아도 되게).
                let pending = null;
                for (const name of ["server_url", "api_key"]) {
                    const widget = node.widgets?.find((item) => item.name === name);
                    if (!widget) continue;
                    const previous = widget.callback;
                    widget.callback = function () {
                        const callbackResult = previous?.apply(this, arguments);
                        clearTimeout(pending);
                        pending = setTimeout(() => refreshPromptProfiles(node, button).catch(() => {}), 700);
                        return callbackResult;
                    };
                }
            }
            if (isMiniMaxReference) {
                const onConnectionsChange = node.onConnectionsChange;
                node.onConnectionsChange = function () {
                    const callbackResult = onConnectionsChange?.apply(this, arguments);
                    queueMicrotask(() => syncMiniMaxReferenceInputs(node));
                    return callbackResult;
                };
            } else if (nodeData.name === "RemoteConditioning") {
                const countWidget = node.widgets?.find((widget) => widget.name === "image_count");
                if (countWidget) {
                    const onCountChanged = countWidget.callback;
                    countWidget.callback = function () { const callbackResult = onCountChanged?.apply(this, arguments); ensureVisibleImageInput(node); return callbackResult; };
                }
            }
            if (isMiniMaxReference) syncMiniMaxReferenceInputs(node);
            else if (nodeData.name === "RemoteConditioning") ensureVisibleImageInput(node);
            node.setSize?.(node.computeSize?.() || node.size);
            // 칸 이름과 주소·모델 이름이 잘리지 않을 만큼(새로 만든 노드만; 저장된 크기는 onConfigure가 되돌린다).
            if (isPromptEnhancer && node.size?.[0] < 340) node.setSize?.([340, node.size[1]]);
            return result;
        };
        nodeType.prototype.onConfigure = function () {
            const result = onConfigure?.apply(this, arguments);
            if (isMiniMax) {
                normalizeMiniMaxVaeInputs(this);
                restorePolicyDefaults(this);
                queueMicrotask(() => restorePolicyDefaults(this));
            }
            if (nodeData.name === "RemoteMiniMaxH3ReferenceEncode") queueMicrotask(() => {
                normalizeMiniMaxVaeInputs(this);
                syncMiniMaxReferenceInputs(this);
            });
            else if (nodeData.name === "RemoteMiniMaxH3ImageToVideo") queueMicrotask(() => normalizeMiniMaxVaeInputs(this));
            else if (nodeData.name === "RemotePromptEnhancer") queueMicrotask(() => {
                removeObsoletePromptManagerInput(this);
                syncPromptMediaInputs(this);
                updateProfileDescription(this);
                // 저장된 서버의 프로필을 불러온다: 드롭다운이 열기 전부터 그 서버 목록을 보여 주도록(수동 새로고침 불필요).
                const button = this._remotePromptRefreshButton;
                if (button) refreshPromptProfiles(this, button).catch(() => {});
            });
            else if (nodeData.name === "RemoteConditioning") queueMicrotask(() => ensureVisibleImageInput(this));
            return result;
        };
    },
});
