// Keeps the lists of the tree beside a page open from one page to the next, and opens and closes them gently.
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

// the page comes with only its own package open
const own = lists.find(list => list.open)?.parentElement;
const names = JSON.parse(sessionStorage.getItem("tree-open") ?? "[]");
for (const list of lists) list.open ||= names.includes(list.dataset.list);

addEventListener("pagehide", () => {
    const open = lists.filter(list => list.open).map(list => list.dataset.list);
    sessionStorage.setItem("tree-open", JSON.stringify(open));
});

// Scrolls just far enough to show the whole package that the page is in. That is the same for each of its pages, so the
// package stays still from one to the next. In a low window it goes on, until the link to the page is in sight.
const margin = 12;
const start = tree.getBoundingClientRect().top;
const showEndOf = part => part.getBoundingClientRect().bottom - start + margin - column.clientHeight;
const link = tree.querySelector("[aria-current]");
if (own) column.scrollTop = Math.min(own.getBoundingClientRect().top - start - margin, showEndOf(own));
if (link) column.scrollTop = Math.max(column.scrollTop, showEndOf(link));
