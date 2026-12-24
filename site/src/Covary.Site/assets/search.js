// The search. SearchIndex.cs writes the entries that it looks through, and SearchPage.razor has the look of a result.

const mostResults = 20; // of the guide and the lessons together, and of the library

// ----- words -----

// The edges of the words in a name, such as Cumulative|Probability and P|Value, and of those in a sentence.
const wordEdge = /(?<=[^\p{L}\p{N}])|(?=[^\p{L}\p{N}])|(?<=[\p{Ll}\p{N}])(?=\p{Lu})|(?<=\p{Lu})(?=\p{Lu}\p{Ll})/u;

// The words and what is between them. A letter with a hyphen is no word of its own, so t-test stays whole.
const split = text => text
    .split(/(?<!\p{L})(\p{L}-\p{L}+)/u)
    .flatMap((part, i) => i % 2 === 1 ? [part] : part.split(wordEdge));

const readWord = part => part.replace("-", "").toLowerCase();

// PValue and p-value give pvalue, and the parts of both, because somebody may type any of them.
function wordsOf(text) {
    const names = text.match(/[\p{L}\p{N}]+/gu) ?? [];
    return [...new Set([...split(text), ...names].map(readWord).filter(word => /[\p{L}\p{N}]/u.test(word)))];
}

// The initials of each three long words in a row, by the place of the first, such as cdf for cumulative distribution
// function. Short words, such as of, would give too many by accident.
function initialsOf(text) {
    const words = text.toLowerCase().split(/[^\p{L}]+/u);
    return words
        .map((_, i) => words.slice(i, i + 3))
        .map(three => three.every(word => word.length > 3) ? three.map(word => word[0]).join("") : "");
}

const hasStart = (words, start) => words.some(word => word.startsWith(start));

// How many letters to add, leave out, replace or swap with the next one, to get from the word to the start of another.
// This is the Damerau-Levenshtein distance. rows[i][j] is for the first i letters of one and the first j of the other.
function countTypos(word, other) {
    const rows = [Array.from({ length: other.length + 1 }, (_, j) => j)];

    for (let i = 1; i <= word.length; i++) {
        rows.push([i]);
        for (let j = 1; j <= other.length; j++) {
            const isSame = word[i - 1] === other[j - 1];
            const isSwapped = i > 1 && j > 1 && word[i - 1] === other[j - 2] && word[i - 2] === other[j - 1];

            rows[i][j] = Math.min(
                rows[i - 1][j] + 1,
                rows[i][j - 1] + 1,
                rows[i - 1][j - 1] + (isSame ? 0 : 1),
                isSwapped ? rows[i - 2][j - 2] + 1 : Infinity);
        }
    }

    return Math.min(...rows[word.length]);
}

// ----- finding -----

// Binomial.Probability is a member, and Binomial its owner.
function readEntry(entry) {
    const [ownName, owner = ""] = entry.name.replace(/<.*/, "").split(".").reverse();
    return {
        ...entry,
        ownName,
        nameWords: wordsOf(ownName),
        ownerWords: wordsOf(owner),
        summaryWords: wordsOf(entry.summary),
        textWords: wordsOf(`${entry.text} ${entry.place}`),
        initials: initialsOf(entry.summary),
    };
}

// From 10, for a name of only this word that is also the first in the summary, to 0 for a word that is nowhere.
function scoreOf(entry, word) {
    // the name counts most, above all if it is the word itself, and else more if the word is a large part of it
    let score = 0;
    if (entry.ownName.toLowerCase() === word) score = 8;
    else if (hasStart(entry.nameWords, word)) score = 4 + 2 * word.length / entry.ownName.length;
    else if (hasStart(entry.ownerWords, word)) score = 2;

    // then the summary, where an early word counts more than a late one, and more than initials
    const place = entry.summaryWords.findIndex(other => other.startsWith(word));
    if (place >= 0) return score + 1 + 1 / (1 + place);

    const initialsPlace = entry.initials.indexOf(word);
    if (initialsPlace >= 0) return score + 0.5 + 1 / (1 + initialsPlace);

    if (score > 0) return score;
    return hasStart(entry.textWords, word) ? 0.5 : 0;
}

// The words that somebody typed. T test is t-test here, and p value is p-value, if an entry has that.
function readQuery(query, entries) {
    const parts = query.split(wordEdge).map(readWord).filter(word => /[\p{L}\p{N}]/u.test(word));
    const words = [];

    for (let i = 0; i < parts.length; i++) {
        const pair = parts[i] + parts[i + 1];
        const isOne = parts[i].length === 1 && entries.some(entry => scoreOf(entry, pair) > 0);
        words.push(isOne ? pair : parts[i]);
        if (isOne) i++;
    }

    return words;
}

// The word itself if an entry has it, or else the one that somebody probably meant, or undefined.
function correct(word, entries) {
    if (entries.some(entry => scoreOf(entry, word) > 0)) return word;

    // a short word is too close to many others
    let fewest = word.length < 5 ? 0 : word.length < 8 ? 1 : 2;
    let closest;
    for (const other of new Set(entries.flatMap(entry => [...entry.nameWords, ...entry.summaryWords]))) {
        const typos = countTypos(word, other);
        if (typos < fewest || (typos === fewest && closest === undefined)) [fewest, closest] = [typos, other];
    }

    return closest;
}

// The entries that have every word, the best first.
function find(entries, words) {
    const scored = entries
        .map(entry => ({ entry, scores: words.map(word => scoreOf(entry, word)) }))
        .filter(({ scores }) => scores.every(score => score > 0))
        .map(({ entry, scores }) => {
            const score = scores.reduce((sum, score) => sum + score, 0);

            // most who look for a variance want to work one out, and not the property of a distribution
            return { entry, score: entry.isProperty ? score / 2 : score };
        });

    // with the same score, a short name goes before a long one
    scored.sort((a, b) => b.score - a.score || a.entry.name.length - b.entry.name.length);

    // many types inherit the same comment, such as that of Mean. After the first, the others go to the end
    const found = scored.map(({ entry }) => entry);
    const summaries = found.map(entry => entry.summary);
    const isFirst = (entry, i) => entry.summary === "" || summaries.indexOf(entry.summary) === i;
    return [...found.filter(isFirst), ...found.filter((entry, i) => !isFirst(entry, i))];
}

// The words may differ from the query, if it has a word that no entry has.
function search(index, query) {
    const entries = [...index.lessons, ...index.library];
    const typed = readQuery(query, entries);
    const words = typed.map(word => correct(word, entries));
    const canFind = words.length > 0 && !words.includes(undefined);

    return {
        words,
        unknown: typed.filter((word, i) => word !== words[i]),
        lessons: canFind ? find(index.lessons, words) : [],
        library: canFind ? find(index.library, words) : [],
    };
}

// The summary, or the first sentence with a word that is neither there nor in the name. An equation such as
// \frac{1}{2} is only drawn on its own page, so a sentence with one is passed over.
function excerptOf(entry, words) {
    const seen = [...entry.nameWords, ...entry.ownerWords, ...entry.summaryWords];
    const hidden = words.find(word => !hasStart(seen, word));
    if (hidden === undefined) return entry.summary;

    return entry.text.split(/(?<=\.) /)
        .find(sentence => !sentence.includes("\\") && hasStart(wordsOf(sentence), hidden)) ?? entry.summary;
}

// ----- the page -----

// Writes the text with a mark on each of the words. It is never read as HTML.
function write(element, text, words) {
    for (const part of split(text)) {
        const isFound = words.some(word => readWord(part).startsWith(word));
        const node = isFound ? document.createElement("mark") : document.createTextNode("");
        node.textContent = part;

        // on a phone, a long name breaks between its words
        if (element.localName === "code" && /^\p{Lu}/u.test(part)) element.append(document.createElement("wbr"));
        element.append(node);
    }
}

function showResults(section, entries, words) {
    if (section === null) return; // a site without lessons has no place for them

    const items = entries.slice(0, mostResults).map(entry => {
        const item = section.querySelector("template").content.cloneNode(true);
        const link = item.querySelector("a");
        const [place, summary] = item.querySelectorAll("p");

        link.href = entry.address;
        write(link.firstElementChild, entry.name, words);
        place.textContent = entry.place;
        write(summary, excerptOf(entry, words), words);
        return item;
    });

    section.querySelector("ol").replaceChildren(...items);
    section.hidden = items.length === 0;
}

function describe(query, { words, unknown, lessons, library }) {
    const count = lessons.length + library.length;
    if (count === 0) return `No results for ${query}. Try fewer words, or start from the lists below.`;

    const shown = Math.min(lessons.length, mostResults) + Math.min(library.length, mostResults);
    return `${count} ${count === 1 ? "result" : "results"} for ${unknown.length > 0 ? words.join(" ") : query}`
        + (unknown.length > 0 ? `, because nothing has ${unknown.join(" or ")}` : "")
        + (shown < count ? `. These are the best ${shown}.` : "");
}

function startSearch(form) {
    const field = form.elements.q;
    const pageTitle = document.title;
    const { lessons, library } = JSON.parse(document.getElementById("index").textContent);
    const index = { lessons: lessons.map(readEntry), library: library.map(readEntry) };

    function update() {
        const query = field.value.trim();
        const results = search(index, query);
        const count = query === "" ? 0 : results.lessons.length + results.library.length;

        document.title = query === "" ? pageTitle : `${query}: ${pageTitle}`;
        document.getElementById("found").textContent = query === "" ? "" : describe(query, results);
        document.getElementById("everything").hidden = count > 0;
        showResults(document.getElementById("lessons"), count > 0 ? results.lessons : [], results.words);
        showResults(document.getElementById("library"), count > 0 ? results.library : [], results.words);
    }

    field.value = new URLSearchParams(location.search).get("q") ?? "";
    update();
    if (field.value === "") field.focus();

    // the address keeps the words, so that Back returns to the results, and a link to them works
    field.addEventListener("input", () => {
        update();

        // last, because Safari may refuse this when somebody types fast
        const query = new URLSearchParams({ q: field.value });
        history.replaceState(null, "", field.value === "" ? location.pathname : `?${query}`);
    });

    // the results are there already, so Enter goes to the first one, and Enter again opens it
    form.addEventListener("submit", event => {
        event.preventDefault();
        document.querySelector("ol a")?.focus();
    });
}

// only the field of the search page is #words. The box on another page is a plain form that leads there
const searchForm = document.querySelector("form[role=search]:has(#words)");
if (searchForm !== null) startSearch(searchForm);

// Ctrl+K leads here from any page, and on this one it selects the words. On a Mac it is Cmd+K, because Ctrl+K deletes
// the rest of a line there.
document.addEventListener("keydown", event => {
    const isMac = navigator.platform.startsWith("Mac");
    if (event.key !== "k" || !(isMac ? event.metaKey : event.ctrlKey)) return;

    event.preventDefault();
    if (searchForm === null) {
        location.href = "/search/";
    } else {
        searchForm.elements.q.focus();
        searchForm.elements.q.select();
    }
});
