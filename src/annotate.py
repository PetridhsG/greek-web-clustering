"""Label the sample of websites in the browser. Every click is saved at once; stop and continue whenever you want.

From a terminal, in the project folder:  python -m src.annotate
From the notebook:                       from src.annotate import annotate; annotate()
To resolve the disagreements together:   python -m src.annotate resolve

Reads:  data/annotation/sample.csv (domain, url, text), made by the notebook (section 4.2)
Writes: data/annotation/<name>.csv (domain, text, label, confidence, opened), one file per annotator
        with "resolve": only the column final of data/annotation/disagreements_round2.csv (notebook, section 4.6)
"""

import csv
import json
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ANNOTATORS = ["Giannis", "Alex"]          # add a name here and it appears on the first page

ANNOTATION_DIR = Path("data/annotation")
SAMPLE_FILE = ANNOTATION_DIR / "sample.csv"
DISAGREEMENTS_FILE = ANNOTATION_DIR / "disagreements_round2.csv"           # the ones we did not resolve in the first round
COLUMNS = ["domain", "text", "label", "confidence", "opened"]

LABELS = {
    "ESHOP": "its main purpose is to sell products through a cart, whatever it sells",
    "TOURISM": "hotels, rooms, villas, travel agencies, travel guides, tours, activities, car and boat rental",
    "FOOD": "restaurants, cafes, bakeries, producers of food and drink (wineries, olive oil, dairy)",
    "HEALTH_BEAUTY": "doctors, dentists, psychologists, physiotherapists, labs, hospitals, care homes, pharmacies, opticians, vets, beauty, gyms",
    "CONSTRUCTION_HOME": "builders, engineers, architects, renovation, plumbers, painters, furniture, doors and windows, energy, estate agents",
    "VEHICLES_TRANSPORT": "car sales, repairs, parts, vehicle inspection, moving companies, buses, taxis, logistics",
    "INDUSTRY_TRADE": "factories, wholesale, machinery, packaging, professional equipment",
    "SERVICES": "lawyers, accountants, consultants, insurance, customs brokers, marketing, IT and software, photographers, printing, event venues, device repairs, cleaning, pest control, funerals",
    "MEDIA": "news, magazines, blogs, radio, TV",
    "EDUCATION_CULTURE": "schools, tutoring, languages, dance and driving schools, museums, theatre groups, artists, writers, book publishers",
    "PUBLIC_NONPROFIT": "municipalities, ministries, associations, unions, political groups, churches, NGOs, sports clubs, races, EU projects",
    "GAMBLING": "casinos, betting, slots, and websites that review or advertise them",
    "OTHER": "none of the above, or the text is not enough to decide",
}
RULES = [
    "Read the text and choose the MAIN purpose of the website. Every website gets exactly one label.",
    "A shop with a cart is ESHOP. A shop that only presents its products goes to its sector.",
    "A producer that also sells online goes to its sector (a winery is FOOD), unless the website is mostly a product catalogue with a cart: then it is ESHOP.",
    "If it is for a building or a home, it is CONSTRUCTION_HOME and not INDUSTRY_TRADE.",
    "Judge what the text says, not the name: a casino page under the name of a cycling website is GAMBLING.",
    "If the text is not clear, open the website with its link. The page remembers that you opened it.",
    "OTHER is not for doubts. If you are not sure, choose the best label and tick 'I am not sure'.",
    "Work alone, and do not discuss any website until everyone has finished.",
]


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:          # with or without the mark that Excel needs
        return list(csv.DictReader(f))


def file_of(name):
    return ANNOTATION_DIR / f"{name.lower()}.csv"


def load_labels(name, sample):
    """What this annotator has saved so far: {domain: row}. Stops if it is for other websites."""
    rows = {r["domain"]: r for r in read_csv(file_of(name))} if file_of(name).exists() else {}
    if not rows.keys() <= {s["domain"] for s in sample}:
        raise ValueError(f"{file_of(name)} has labels for another sample: move it away first")
    return rows


def save_label(answer, sample):
    """Save one answer. The file is replaced only when the new one is complete, so it is never half written."""
    name, domain, label = answer["name"], answer["domain"], answer["label"]
    text = {s["domain"]: s["text"] for s in sample}
    if name not in ANNOTATORS or label not in LABELS or domain not in text:
        raise ValueError("unknown annotator, label or website")
    rows = load_labels(name, sample)
    rows[domain] = {"domain": domain, "text": text[domain], "label": label,
                    "confidence": "unsure" if answer["unsure"] else "sure", "opened": "yes" if answer["opened"] else "no"}
    part = file_of(name).with_suffix(".part")
    with open(part, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows(rows[s["domain"]] for s in sample if s["domain"] in rows)
    part.replace(file_of(name))


def save_final(answer):
    """Save the final label of one disagreement. The labels that each annotator chose alone do not change."""
    rows = read_csv(DISAGREEMENTS_FILE)
    row = next((r for r in rows if r["domain"] == answer["domain"]), None)
    if row is None or answer["label"] not in LABELS:
        raise ValueError("unknown label or website")
    row["final"] = answer["label"]
    part = DISAGREEMENTS_FILE.with_suffix(".part")
    with open(part, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    part.replace(DISAGREEMENTS_FILE)


def annotate(resolve=False):
    """Open the annotation page in the browser and wait until "Save and stop" (or Ctrl+C, or the notebook's stop button)."""
    if not SAMPLE_FILE.exists():
        raise FileNotFoundError(f"{SAMPLE_FILE} is missing: run section 4.2 of the notebook first")
    sample = read_csv(SAMPLE_FILE)
    if resolve:                                               # only the disagreements, in the order of their file
        first = {r["domain"]: r for r in read_csv(DISAGREEMENTS_FILE)}
        sample = [s | {"first": {name: first[s["domain"]][name] for name in ANNOTATORS}} for s in sample if s["domain"] in first]
    lock = threading.Lock()                                   # one save at a time

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind="application/json", status=200):
            body = (body if isinstance(body, str) else json.dumps(body)).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urlparse(self.path)
            try:
                if url.path == "/":
                    self.send(PAGE, "text/html")
                elif url.path == "/setup":
                    self.send({"annotators": ANNOTATORS, "labels": LABELS, "rules": RULES[:5] if resolve else RULES, "sample": sample, "resolve": resolve})
                elif url.path == "/labels" and resolve:
                    self.send({r["domain"]: {"label": r["final"]} for r in read_csv(DISAGREEMENTS_FILE) if r["final"]})
                elif url.path == "/labels":
                    name = parse_qs(url.query)["name"][0]
                    if name not in ANNOTATORS:
                        raise ValueError("unknown annotator")
                    rows = load_labels(name, sample)
                    self.send({d: {"label": r["label"], "unsure": r["confidence"] == "unsure", "opened": r["opened"] == "yes"}
                               for d, r in rows.items()})
                else:
                    self.send({"error": "not found"}, status=404)
            except (OSError, ValueError, KeyError) as error:
                self.send({"error": str(error)}, status=500)

        def do_POST(self):
            if self.headers.get("Content-Type") != "application/json":      # only our page sends this, not other websites
                return self.send({"error": "expected JSON"}, status=400)
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/stop":
                self.send({"ok": True})
                threading.Thread(target=self.server.shutdown).start()
                return
            try:
                with lock:
                    save_final(json.loads(body)) if resolve else save_label(json.loads(body), sample)
                self.send({"ok": True})
            except (OSError, ValueError, KeyError) as error:                 # e.g. the CSV is open in Excel
                self.send({"error": str(error)}, status=500)

        def log_message(self, *args):                                        # no line per click
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:           # only this computer can open it
        address = f"http://127.0.0.1:{server.server_port}/"
        print(f"The annotation page is open in the browser: {address}\nIt runs until you press 'Save and stop' there.", flush=True)
        webbrowser.open(address)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    if resolve:
        print(f"{sum(bool(r['final']) for r in read_csv(DISAGREEMENTS_FILE))} of {len(sample)} disagreements have a final label")
        return
    for name in ANNOTATORS:
        done = len(read_csv(file_of(name))) if file_of(name).exists() else 0
        print(f"{name}: {done} of {len(sample)} labelled")


PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Annotation</title>
<style>
  :root { color-scheme: light dark; --line: light-dark(#d0d0cc, #444); --soft: light-dark(#f3f3f0, #262626); --blue: #2a78d6; }
  body { font: 16px/1.5 system-ui, sans-serif; max-width: 1300px; margin: 0 auto; padding: 16px; }
  button { font: inherit; padding: 8px 14px; border: 1px solid var(--line); border-radius: 6px; background: var(--soft);
           color: inherit; cursor: pointer; }
  button:hover, button:focus-visible { border-color: var(--blue); }
  [hidden] { display: none !important; }
  #who { text-align: center; margin-top: 18vh; }
  #who button { font-size: 1.2em; margin: 8px; padding: 12px 32px; }
  .bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
  .bar .space { flex: 1; }
  progress { width: 100%; height: 8px; margin: 10px 0; accent-color: var(--blue); }
  main { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
  h1 { font-size: 1.4em; margin: 0; overflow-wrap: anywhere; }
  #text { height: 62vh; overflow-y: auto; white-space: pre-wrap; overflow-wrap: anywhere; padding: 12px; margin-top: 8px;
          border: 1px solid var(--line); border-radius: 6px; }
  #labels { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-top: 8px; }
  #labels button { text-align: left; padding: 5px 10px; line-height: 1.25; font-size: .9em; }
  #labels small { display: block; opacity: .75; }
  #labels button[aria-pressed=true] { background: var(--blue); border-color: var(--blue); color: #fff; }
  #message { color: light-dark(#b3261e, #ff8a80); font-weight: 600; }
  @media (max-width: 800px) { main { grid-template-columns: 1fr; } #text { height: 40vh; } }
</style>
</head>
<body>
<div id="who"><h1>Who are you?</h1><p id="names"></p></div>
<div id="work" hidden>
  <div class="bar">
    <b id="name"></b><span id="count"></span><span class="space"></span>
    <button id="back">&larr; Back</button><button id="next">Next &rarr;</button>
    <button id="unlabelled">Next without a label</button><button id="stop">Save and stop</button>
  </div>
  <progress id="progress"></progress>
  <p id="message" role="alert"></p>
  <main>
    <section>
      <h1 id="domain"></h1>
      <a id="link" target="_blank" rel="noopener noreferrer">Open the website</a>
      <div id="text" tabindex="0"></div>
    </section>
    <section>
      <label id="doubt"><input type="checkbox" id="unsure"> I am not sure (tick it before you choose the label)</label>
      <b id="first"></b>
      <div id="labels"></div>
    </section>
  </main>
  <details><summary>Rules</summary><ol id="rules"></ol></details>
</div>
<div id="bye" hidden><h1>Saved. You can close this page.</h1><p>Run the script again to continue.</p></div>
<script>
const $ = id => document.getElementById(id);
let setup, me, done, at = 0, opened = false, busy = false;

async function ask(path, body) {
  let reply, data;
  try {
    reply = await fetch(path, body && {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
    data = await reply.json();
  } catch { throw Error("the script is not running. Start it again and reload this page."); }
  if (!reply.ok) throw Error(data.error);
  return data;
}

function add(parent, tag, text) {
  const e = document.createElement(tag);
  e.textContent = text;                                  // always as text: a website's text never runs as code
  parent.append(e);
  return e;
}

function show(i) {
  at = Math.max(0, Math.min(i, setup.sample.length - 1));
  const site = setup.sample[at], mine = done[site.domain];
  opened = mine?.opened ?? false;
  $("domain").textContent = `${at + 1}. ${site.domain}`;
  $("link").href = site.url;
  $("text").textContent = site.text;
  $("text").scrollTop = 0;
  $("unsure").checked = mine?.unsure ?? false;
  if (setup.resolve) $("first").textContent = Object.entries(site.first).map(([name, label]) => `${name}: ${label}`).join("  |  ");
  for (const b of $("labels").children) b.setAttribute("aria-pressed", b.dataset.label === mine?.label);
  const n = Object.keys(done).length;
  $("count").textContent = `${n} of ${setup.sample.length} labelled`;
  $("progress").max = setup.sample.length;
  $("progress").value = n;
  $("back").disabled = at === 0;
  $("next").disabled = at === setup.sample.length - 1;
  $("message").textContent = n === setup.sample.length ? "All the websites have a label. You can press Save and stop." : "";
}

function nextUnlabelled() {                              // after this one, and then from the start
  const n = setup.sample.length;
  for (let k = 1; k <= n; k++) if (!done[setup.sample[(at + k) % n].domain]) return show((at + k) % n);
  show(at);
}

async function save(label) {                             // true only if the script has written it in the file
  if (busy) return false;
  busy = true;
  const answer = {label, unsure: $("unsure").checked, opened}, domain = setup.sample[at].domain;
  try {
    await ask("/save", {name: me, domain, ...answer});
    done[domain] = answer;
    return true;
  } catch (e) {
    $("message").textContent = `NOT SAVED: ${e.message}`;
    return false;
  } finally { busy = false; }
}

async function start(name) {
  try { done = await ask(`/labels?name=${encodeURIComponent(name)}`); }
  catch (e) { return alert(e.message); }
  me = name;
  $("name").textContent = setup.resolve ? "Final labels" : name;
  $("who").hidden = true;
  $("work").hidden = false;
  at = -1;
  nextUnlabelled();
}

$("back").onclick = () => busy || show(at - 1);
$("next").onclick = () => busy || show(at + 1);
$("unlabelled").onclick = () => busy || nextUnlabelled();
$("link").onclick = async () => { if (setup.resolve) return; opened = true; const mine = done[setup.sample[at].domain]; if (mine) await save(mine.label); };
$("unsure").onchange = async () => { const mine = done[setup.sample[at].domain]; if (mine) await save(mine.label); };
$("stop").onclick = async () => {
  try { await ask("/stop", {}); $("work").hidden = true; $("bye").hidden = false; }
  catch (e) { $("message").textContent = e.message; }
};

ask("/setup").then(data => {
  setup = data;
  for (const name of setup.annotators) add($("names"), "button", name).onclick = () => start(name);
  for (const rule of setup.rules) add($("rules"), "li", rule);
  for (const [label, use] of Object.entries(setup.labels)) {
    const b = add($("labels"), "button", label);
    b.dataset.label = label;
    add(b, "small", use);
    b.onclick = async () => { if (await save(label)) nextUnlabelled(); };
  }
  if (setup.resolve) { $("doubt").hidden = true; start(setup.annotators[0]); }
}).catch(e => { $("names").textContent = e.message; });
</script>
</body>
</html>
"""


if __name__ == "__main__":
    annotate(resolve="resolve" in sys.argv[1:])
