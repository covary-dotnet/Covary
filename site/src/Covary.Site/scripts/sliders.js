// Runs the code of a lesson again when the reader moves a slider. It is the same C#, as WebAssembly, and Program.cs in
// Covary.Site.Browser is its entrance. CodeStep.razor writes the sliders and the places for the results.

const lesson = document.querySelector("[data-lesson]").dataset.lesson;
const runtime = document.querySelector("[data-runtime-src]").dataset.runtimeSrc;
const inputs = [...document.querySelectorAll("[data-slider] input")];
const values = [...document.querySelectorAll("[data-value]")];
const messages = [...document.querySelectorAll("[data-message]")];
const results = [...document.querySelectorAll("[data-result]")];

// ----- the code of the lesson -----

let program;
const load = () => program ??= start().catch(error => {
    program = undefined; // the next move tries again
    throw error;
});

async function start() {
    const { dotnet } = await import(runtime);
    const { getAssemblyExports } = await dotnet.create();
    return (await getAssemblyExports("Covary.Site.Browser")).Covary.Site.Browser.Program;
}

// ----- what the reader sees -----

const built = results.map(result => result.innerHTML);
let shown = built;

function show(html) {
    results.forEach((result, i) => {
        if (html[i] !== shown[i]) result.innerHTML = html[i];
    });
    shown = html;
}

const showValues = () => inputs.forEach((input, i) => values[i].textContent = input.value);

// Only below the slider that moved last, because a screen reader reads each place aloud.
let moved;
function say(message) {
    const here = messages.find(place => moved.compareDocumentPosition(place) & Node.DOCUMENT_POSITION_FOLLOWING);
    for (const place of messages) place.textContent = place === here ? message : "";
}

function goBack(error, reason) {
    console.error(error);
    for (const input of inputs) input.value = input.defaultValue;
    showValues();
    show(built);
    say(`${reason}, so every slider is back at its start.`);
}

// ----- moving a slider -----

let isBusy = false;
let isStale = false;

// Draws once for each frame at most, so a value that comes and goes in between is never drawn.
async function draw() {
    isStale = true;
    if (isBusy) return;
    isBusy = true;

    const slow = setTimeout(say, 300, "Loading the live version");
    let reason = "The live version did not load";
    try {
        const { Run } = await load();
        reason = "The code fails with these values";
        clearTimeout(slow);
        say("");

        while (isStale) {
            isStale = false;
            // the page was built on another computer, where a last digit can differ, so go back to exactly what it had
            const isAtStart = inputs.every(input => input.valueAsNumber === Number(input.defaultValue));
            // only the preview has to wait here, because it asks its server
            show(isAtStart ? built : await Run(lesson, inputs.map(input => input.valueAsNumber)));
            await new Promise(requestAnimationFrame);
        }
    } catch (error) {
        clearTimeout(slow);
        goBack(error, reason);
    } finally {
        isBusy = false;
    }
}

for (const input of inputs) {
    input.addEventListener("input", () => {
        moved = input;
        showValues();
        draw();
    });
}

// Load a little before the reader gets there. Somebody who saves data waits for it only if they move a slider.
if (!navigator.connection?.saveData) {
    const observer = new IntersectionObserver(entries => {
        if (!entries.some(entry => entry.isIntersecting)) return;
        observer.disconnect();
        load().catch(() => { }); // draw tells the reader
    }, { rootMargin: "400px" });

    for (const input of inputs) observer.observe(input);
}
