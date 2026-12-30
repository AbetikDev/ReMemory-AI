/**
 * Interface language. The Ukrainian text is the key: tr("Зберегти"), or as a tag for
 * text with values: tr`Відхилити ${code}?` looks up "Відхилити {0}?".
 * "Скасувати|undo" adds a context where one Ukrainian word needs two English ones.
 */
import { EN, EN_SERVER } from "./i18n_en.js";

const KEY = "rememory:lang";
const ATTRIBUTES = ["title", "aria-label", "placeholder", "alt"];
const CYRILLIC = /[А-Яа-яІіЇїЄєҐґ]/;

let lang = localStorage.getItem(KEY) === "en" ? "en" : "uk";

export const getLang = () => lang;
export const locale = () => (lang === "en" ? "en-GB" : "uk-UA");
export const decimal = (v) => (lang === "en" ? String(v) : String(v).replace(".", ","));

export function setLang(next) {
  lang = next;
  localStorage.setItem(KEY, next);
}

const fill = (text, values) => text.replace(/\{(\d+)\}/g, (_, i) => values[i]);

export function tr(text, ...values) {
  const key = Array.isArray(text) ? text.reduce((all, part, i) => `${all}{${i - 1}}${part}`) : text;
  return fill((lang === "en" && EN[key]) || key.split("|")[0], values);
}

let patterns = null;

/** Messages arrive from the server as finished Ukrainian text, so values are recovered by pattern. */
export function trServer(message) {
  // The leading code is for the API; the operator reads the explanation after it
  const text = typeof message === "string" ? translateServer(message).replace(/^ambiguous_repeat: */, "") : message;
  return text === message || !text ? text : text[0].toUpperCase() + text.slice(1);
}

function translateServer(message) {
  if (lang !== "en" || typeof message !== "string" || !CYRILLIC.test(message)) return message;
  if (EN_SERVER[message]) return EN_SERVER[message];
  patterns ??= Object.keys(EN_SERVER)
    .filter((key) => key.includes("{0}"))
    .map((key) => [
      new RegExp(`^${key.replace(/[.*+?^$()|[\]\\]/g, "\\$&").replace(/\{\d+\}/g, "(.+?)")}$`),
      EN_SERVER[key],
    ]);
  for (const [pattern, text] of patterns) {
    const found = message.match(pattern);
    if (found) return fill(text, found.slice(1));
  }
  return message;
}

let slots = null;

/** Texts written in index.html. Anything a script has replaced since is left to that script. */
function collect() {
  const found = [];
  const add = (key, read, write) => CYRILLIC.test(key) && found.push({ key, read, write, last: read() });
  const walker = document.createTreeWalker(document.documentElement, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) {
    const node = walker.currentNode;
    const raw = node.data;
    const text = raw.trim();
    const ctx = node.parentElement.dataset.ctx;
    const [before, after] = text ? [raw.slice(0, raw.indexOf(text)), raw.slice(raw.indexOf(text) + text.length)] : ["", ""];
    add(ctx ? `${text}|${ctx}` : text, () => node.data, (v) => (node.data = before + v + after));
  }
  for (const el of document.querySelectorAll(ATTRIBUTES.map((a) => `[${a}]`).join())) {
    for (const name of ATTRIBUTES) {
      if (el.hasAttribute(name)) add(el.getAttribute(name), () => el.getAttribute(name), (v) => el.setAttribute(name, v));
    }
  }
  return found;
}

export function applyStatic() {
  slots ??= collect();
  document.documentElement.lang = lang;
  for (const slot of slots) {
    if (slot.read() !== slot.last) continue;
    slot.write(tr(slot.key));
    slot.last = slot.read();
  }
}
