/** 이름으로 노드 위젯을 찾는다. 없으면 undefined. */
export function widgetNamed(node, name) {
    return node?.widgets?.find((widget) => widget.name === name);
}

/** 기존 콜백을 먼저 부르고 effect를 잇는다. 원래 반환값을 돌려준다. */
export function callAfter(target, key, effect) {
    const previous = target[key];
    target[key] = function () {
        const result = previous?.apply(this, arguments);
        effect.apply(this, arguments);
        return result;
    };
}
