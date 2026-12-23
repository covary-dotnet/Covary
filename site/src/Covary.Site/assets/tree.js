// Keeps the tree beside a page as the reader left it from one page to the next, and opens and closes it gently.
const tree = document.querySelector("nav[aria-label=Library]");
const column = tree.closest("details");
const lists = [...tree.querySelectorAll("details[data-list]")];
const still = matchMedia("(prefers-reduced-motion: reduce)");

for (const list of lists) {
    const items = list.querySelector("ul");
    let closing = false;

    list.querySelector("summary").addEventListener("click", event => {
        if (still.matches) return;
        event.preventDefault();

        closing = list.open && !closing;
        list.open = true;
        items.getAnimations().forEach(animation => animation.cancel());

        const shut = { height: "0px", paddingBlock: "0px", opacity: 0 };
        const full = { height: `${items.offsetHeight}px`, opacity: 1 };
        items.animate(closing ? [full, shut] : [shut, full], { duration: 200, easing: "ease" }).onfinish = () => {
            if (closing) list.open = false;
            closing = false;
        };
    });
}

const open = JSON.parse(sessionStorage.getItem("tree-open") ?? "[]");
for (const list of lists) list.open ||= open.includes(list.dataset.list);
column.scrollTop = Number(sessionStorage.getItem("tree-scroll"));

addEventListener("pagehide", () => {
    const names = lists.filter(list => list.open).map(list => list.dataset.list);
    sessionStorage.setItem("tree-open", JSON.stringify(names));
    sessionStorage.setItem("tree-scroll", column.scrollTop);
});
