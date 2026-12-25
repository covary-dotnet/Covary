// Switches the examples between C# and F#, and copies the one that is shown. PageFrame reads the choice on the next page.
const page = document.documentElement;
const tabs = [...document.querySelectorAll("[data-show]")];
const mark = () => tabs.forEach(tab => tab.ariaPressed = tab.dataset.show === (page.dataset.code ?? "csharp"));
mark();

for (const tab of tabs) {
    tab.addEventListener("click", () => {
        const top = tab.getBoundingClientRect().top;
        page.dataset.code = tab.dataset.show;
        mark();

        // the examples above it can have another height now, and the one that was pressed stays where it is
        scrollBy({ top: tab.getBoundingClientRect().top - top, behavior: "instant" });
        try {
            sessionStorage.setItem("code", tab.dataset.show);
        } catch {
            // a browser can refuse to store anything, and then the next page starts with C#
        }
    });
}

// Back can show a page as it was left, before the choice was made on another one
addEventListener("pageshow", event => {
    if (!event.persisted) return;
    try {
        page.dataset.code = sessionStorage.getItem("code") ?? "csharp";
    } catch {
        // then the page keeps its own
    }
    mark();
});

for (const button of document.querySelectorAll("[data-copy-code]")) {
    button.addEventListener("click", async () => {
        // one example, or several commands
        const shown = [...button.closest(".code-block").querySelectorAll("code")].filter(code => code.offsetParent);
        try {
            await navigator.clipboard.writeText(shown.map(code => code.textContent).join("\n"));
            button.textContent = "Copied";
        } catch {
            button.textContent = "Select to copy";
        }
        setTimeout(() => button.textContent = "Copy", 1500);
    });
}
