// Copies a command when its box is pressed, or the button in it that the keyboard reaches, and says so for a moment.
for (const box of document.querySelectorAll("[data-copy]")) {
    const status = box.querySelector("[role=status]");

    box.addEventListener("click", async event => {
        // the end of selecting some of the words is a click too
        if (event.target.tagName !== "BUTTON" && !getSelection().isCollapsed) return;

        try {
            await navigator.clipboard.writeText(box.dataset.copy);
            status.textContent = "Copied";
        } catch {
            status.textContent = "Select to copy";
        }

        // a second press starts the moment again
        status.getAnimations().forEach(animation => animation.cancel());
        const steps = { opacity: [0, 1, 1, 0], offset: [0, 0.1, 0.9, 1] };
        status.animate(steps, 1500).onfinish = () => status.textContent = "";
    });
}
