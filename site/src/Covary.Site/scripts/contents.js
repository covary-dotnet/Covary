// Marks, in the tree beside the page, the part of the page that the reader is at.
const links = [...document.querySelectorAll("[data-part]")].filter(link => document.getElementById(link.dataset.part));
const parts = links.map(link => document.getElementById(link.dataset.part));
let marked;

function mark() {
    // the last part whose top is near or above the top of the window, or the last of all at the end of the page
    const atEnd = innerHeight + scrollY >= document.documentElement.scrollHeight - 2;
    const at = atEnd ? parts.length - 1 : parts.findLastIndex(part => part.getBoundingClientRect().top <= 120);
    let link = links[Math.max(at, 0)];

    // a part inside a closed list is marked by the name of the list, and nothing opens or closes by itself
    const list = link?.closest("details[data-list]");
    if (list && !list.open) link = list.parentElement.querySelector("[data-part]");
    if (link === marked) return;

    marked?.removeAttribute("aria-current");
    marked = link;
    marked?.setAttribute("aria-current", "location");
}

addEventListener("scroll", mark, { passive: true });
addEventListener("resize", mark);
document.addEventListener("toggle", mark, true);
mark();
