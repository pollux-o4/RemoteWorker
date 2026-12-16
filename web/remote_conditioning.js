import {restorePolicyDefaults} from './remote_policy_defaults.js';
import {discoverMiniMaxModelDefinitions, applyMiniMaxModelDefinitions} from './remote_model_definitions.js';
import { app } from "../../scripts/app.js";
import { fetchJson, refreshRemoteOptions, refreshRemoteVaeOptions } from "./remote_choices.js";
import { applyPromptProfiles, applyPromptProfilesToVueDefs, refreshPromptProfiles, updateProfileDescription, removeObsoletePromptManagerInput, setupPromptProfileManagerShortcut } from "./remote_profiles.js";
import { callAfter, widgetNamed } from "./remote_widgets.js";
import { normalizeMiniMaxVaeInputs, syncMiniMaxReferenceInputs, syncPromptMediaInputs, ensureVisibleImageInput } from "./remote_sockets.js";
const REFRESH_LABEL = "CLIP 새로고침";
const VAE_REFRESH_LABEL = "VAE 새로고침";
const PROFILE_REFRESH_LABEL = "프로필 새로고침";
let startupPromptProfiles = null;

function addRefreshButton(node, label, refresh) {
    const button = node.addWidget("button", label, "", () => refresh(node, button), { serialize: false });
    return button;
}

function addVaeButton(node, tooltip) {
    const button = node.addWidget("button", VAE_REFRESH_LABEL, "", () => refreshRemoteVaeOptions(node, button), { serialize: false });
    button.options.tooltip = tooltip;
    return button;
}

function configureMiniMax(node) {
    normalizeMiniMaxVaeInputs(node);
    restorePolicyDefaults(node);
    queueMicrotask(() => restorePolicyDefaults(node));
}

const remoteConditioning = {
    created(node) {
        addRefreshButton(node, REFRESH_LABEL, refreshRemoteOptions);
        const countWidget = widgetNamed(node, "image_count");
        if (countWidget) callAfter(countWidget, "callback", () => ensureVisibleImageInput(node));
        ensureVisibleImageInput(node);
    },
    configured(node) {
        queueMicrotask(() => ensureVisibleImageInput(node));
    },
};

const miniMaxReference = {
    created(node) {
        normalizeMiniMaxVaeInputs(node);
        addRefreshButton(node, REFRESH_LABEL, refreshRemoteOptions);
        addVaeButton(node, "원격 VAE 목록 조회");
        callAfter(node, "onConnectionsChange", () => queueMicrotask(() => syncMiniMaxReferenceInputs(node)));
        syncMiniMaxReferenceInputs(node);
    },
    configured(node) {
        configureMiniMax(node);
        queueMicrotask(() => {
            normalizeMiniMaxVaeInputs(node);
            syncMiniMaxReferenceInputs(node);
        });
    },
};

const miniMaxImageToVideo = {
    created(node) {
        normalizeMiniMaxVaeInputs(node);
        addRefreshButton(node, REFRESH_LABEL, refreshRemoteOptions);
        addVaeButton(node, "원격 VAE 목록 조회");
    },
    configured(node) {
        configureMiniMax(node);
        queueMicrotask(() => normalizeMiniMaxVaeInputs(node));
    },
};

const vaeSelector = {
    created(node) {
        addVaeButton(node, "MiniMax 노드와 같은 서버의 VAE 선택");
    },
};

const promptEnhancer = {
    created(node) {
        removeObsoletePromptManagerInput(node);
        const button = addRefreshButton(node, PROFILE_REFRESH_LABEL, refreshPromptProfiles);
        node._remotePromptRefreshButton = button;
        setupPromptProfileManagerShortcut(node);
        node._remotePromptDescriptionButton = node.addWidget("button", "프로필 상세", "", () => {}, { serialize: false });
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
        const profileWidget = widgetNamed(node, "profile_id");
        if (profileWidget) {
            callAfter(profileWidget, "callback", () => {
                updateProfileDescription(node);
                queueMicrotask(() => syncPromptMediaInputs(node));
            });
        }
        updateProfileDescription(node);
        callAfter(node, "onResize", () => updateProfileDescription(node));
        callAfter(node, "onConnectionsChange", () => queueMicrotask(() => syncPromptMediaInputs(node)));
        queueMicrotask(() => syncPromptMediaInputs(node));
        // 주소나 키를 고치면 목록을 알아서 다시 읽는다(새로고침 버튼을 찾지 않아도 되게).
        let pending = null;
        for (const name of ["server_url", "api_key"]) {
            const widget = widgetNamed(node, name);
            if (!widget) continue;
            callAfter(widget, "callback", () => {
                clearTimeout(pending);
                pending = setTimeout(() => refreshPromptProfiles(node, button).catch(() => {}), 700);
            });
        }
    },
    sized(node) {
        // 칸 이름과 주소·모델 이름이 잘리지 않을 만큼(새로 만든 노드만; 저장된 크기는 onConfigure가 되돌린다).
        if (node.size?.[0] < 340) node.setSize?.([340, node.size[1]]);
    },
    configured(node) {
        queueMicrotask(() => {
            removeObsoletePromptManagerInput(node);
            syncPromptMediaInputs(node);
            updateProfileDescription(node);
            // 저장된 서버의 프로필을 불러온다: 드롭다운이 열기 전부터 그 서버 목록을 보여 주도록(수동 새로고침 불필요).
            const button = node._remotePromptRefreshButton;
            if (button) refreshPromptProfiles(node, button).catch(() => {});
        });
    },
};

const NODE_SETUPS = {
    RemoteConditioning: remoteConditioning,
    RemoteMiniMaxH3ReferenceEncode: miniMaxReference,
    RemoteMiniMaxH3ImageToVideo: miniMaxImageToVideo,
    RemoteVAESelector: vaeSelector,
    RemotePromptEnhancer: promptEnhancer,
};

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
        const setup = NODE_SETUPS[nodeData?.name];
        if (!setup) return;
        callAfter(nodeType.prototype, "onNodeCreated", function () {
            setup.created(this);
            this.setSize?.(this.computeSize?.() || this.size);
            setup.sized?.(this);
        });
        if (setup.configured) callAfter(nodeType.prototype, "onConfigure", function () { setup.configured(this); });
    },
});
