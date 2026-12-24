// Copies the words of a button when it is pressed, and says so for a moment.
for (const button of document.querySelectorAll("button[data-copy]")) {
    const status = button.querySelector("[role=status]");

    button.addEventListener("click", async () => {
        try {
            await navigator.clipboard.writeText(button.dataset.copy);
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
