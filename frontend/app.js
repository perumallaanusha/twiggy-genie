const API_ROOT = "/api";
const TOKEN_KEY = "twiggyToken";

const authScreen = document.querySelector("#authScreen");
const appScreen = document.querySelector("#appScreen");
const authForm = document.querySelector("#authForm");
const authError = document.querySelector("#authError");
const authTabs = [...document.querySelectorAll(".auth-tab")];
const signupFields = document.querySelector("#signupFields");
const authTitle = document.querySelector("#authTitle");
const authSubtitle = document.querySelector("#authSubtitle");
const authSubmit = document.querySelector("#authSubmit");
const chatMessages = document.querySelector("#chatMessages");
const chatForm = document.querySelector("#chatForm");
const chatInput = document.querySelector("#chatInput");
const sendButton = document.querySelector("#sendButton");
const typingIndicator = document.querySelector("#typingIndicator");
const locationButton = document.querySelector("#locationButton");
const locationNotice = document.querySelector("#locationNotice");
const locationNoticeText = document.querySelector("#locationNoticeText");

let authMode = "login";
let profile = null;
let activeLocation = null;
let requestInFlight = false;

function token() {
  return sessionStorage.getItem(TOKEN_KEY);
}

function sessionStorageKey() {
  const currentToken = token() || "guest";
  return `twiggySession:${currentToken.slice(0, 14)}`;
}

function sessionId() {
  const key = sessionStorageKey();
  let value = localStorage.getItem(key);
  if (!value) {
    value = globalThis.crypto?.randomUUID?.() || `tg-${Date.now()}-${Math.random().toString(36).slice(2)}`;
    localStorage.setItem(key, value);
  }
  return value;
}

async function api(path, options = {}) {
  const headers = { "Content-Type": "application/json", ...(options.headers || {}) };
  if (token()) headers.Authorization = `Bearer ${token()}`;
  const response = await fetch(`${API_ROOT}${path}`, { ...options, headers });
  const contentType = response.headers.get("content-type") || "";
  const body = contentType.includes("application/json") ? await response.json() : await response.text();
  if (!response.ok) {
    const detail = typeof body === "object" ? body.detail : body;
    const error = new Error(detail || `Request failed (${response.status})`);
    error.status = response.status;
    throw error;
  }
  return body;
}

function setAuthMode(mode) {
  authMode = mode;
  const signup = mode === "signup";
  signupFields.hidden = !signup;
  document.querySelector("#password").autocomplete = signup ? "new-password" : "current-password";
  authTitle.textContent = signup ? "Let’s make it yours." : "Let’s get you settled.";
  authSubtitle.textContent = signup
    ? "A few details help Twiggy make better picks for you."
    : "Sign in to pick up where your appetite left off.";
  authSubmit.innerHTML = signup ? "Create my account <span aria-hidden=\"true\">↗</span>" : "Sign in <span aria-hidden=\"true\">↗</span>";
  authTabs.forEach((button) => {
    const active = button.dataset.mode === mode;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-selected", String(active));
  });
  authError.hidden = true;
}

function showAuthError(message) {
  authError.textContent = message;
  authError.hidden = false;
}

function showAuth() {
  authScreen.hidden = false;
  appScreen.hidden = true;
}

async function openApp() {
  try {
    profile = await api("/auth/me");
    authScreen.hidden = true;
    appScreen.hidden = false;
    renderProfile();
    chatInput.focus({ preventScroll: true });
  } catch (error) {
    sessionStorage.removeItem(TOKEN_KEY);
    showAuth();
    if (error.status !== 401) showAuthError(error.message);
  }
}

function renderProfile() {
  const allergies = Array.isArray(profile.allergens) && profile.allergens.length
    ? `Avoids ${profile.allergens.join(", ")}`
    : "No saved allergens";
  const diet = profile.diet === "nonveg" ? "No diet restriction" : profile.diet[0].toUpperCase() + profile.diet.slice(1);
  document.querySelector("#profileSummary").textContent = `${diet} · ${allergies} · ${profile.city} · ₹${Number(profile.budget).toLocaleString("en-IN")} budget`;
  document.querySelector("#accountEmail").textContent = profile.email || `Food profile · ${profile.city}`;
  document.querySelector("#accountAvatar").textContent = (profile.email || profile.city || "T").trim()[0].toUpperCase();
}

authTabs.forEach((button) => button.addEventListener("click", () => setAuthMode(button.dataset.mode)));

authForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  authError.hidden = true;
  const form = new FormData(authForm);
  const email = String(form.get("email") || "").trim();
  const password = String(form.get("password") || "");
  if (!email || !password) return showAuthError("Add your email and password to continue.");

  const oldLabel = authSubmit.textContent;
  authSubmit.disabled = true;
  authSubmit.textContent = authMode === "signup" ? "Creating your account…" : "Signing you in…";
  try {
    let body = { email, password };
    if (authMode === "signup") {
      const city = String(form.get("city") || "").trim();
      const budget = Number(form.get("budget"));
      if (!city || !Number.isFinite(budget) || budget <= 0) {
        throw new Error("Add your city and a valid meal budget to continue.");
      }
      body = {
        ...body,
        diet: String(form.get("diet")),
        allergens: String(form.get("allergens") || "")
          .split(",").map((item) => item.trim()).filter(Boolean),
        city,
        budget,
      };
    }
    const result = await api(authMode === "signup" ? "/auth/signup" : "/auth/login", {
      method: "POST",
      body: JSON.stringify(body),
    });
    sessionStorage.setItem(TOKEN_KEY, result.token);
    await openApp();
  } catch (error) {
    showAuthError(error.message);
  } finally {
    authSubmit.disabled = false;
    authSubmit.innerHTML = authMode === "signup"
      ? "Create my account <span aria-hidden=\"true\">↗</span>"
      : "Sign in <span aria-hidden=\"true\">↗</span>";
  }
});

document.querySelector("#logoutButton").addEventListener("click", () => {
  sessionStorage.removeItem(TOKEN_KEY);
  activeLocation = null;
  showAuth();
});

function formatRupees(amount) {
  return `₹${Number(amount || 0).toLocaleString("en-IN", { maximumFractionDigits: 2 })}`;
}

function currentTime() {
  return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(new Date());
}

function makeMessage(role, text) {
  const article = document.createElement("article");
  article.className = `message ${role === "user" ? "user-message" : "assistant-message"}`;
  if (role === "assistant") {
    const avatar = document.createElement("div");
    avatar.className = "message-avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "t";
    article.append(avatar);
  }
  const content = document.createElement("div");
  content.className = "message-content";
  const meta = document.createElement("div");
  meta.className = "message-meta";
  const who = document.createElement("b");
  who.textContent = role === "user" ? "You" : "Twiggy";
  const time = document.createElement("span");
  time.textContent = currentTime();
  meta.append(who, time);
  const bubble = document.createElement("div");
  bubble.className = "message-bubble";
  const paragraph = document.createElement("p");
  paragraph.textContent = text;
  bubble.append(paragraph);
  content.append(meta, bubble);
  article.append(content);
  return { article, content };
}

function addUserMessage(text) {
  const message = makeMessage("user", text);
  chatMessages.append(message.article);
  scrollToLatest();
}

function addErrorMessage(text) {
  const item = document.createElement("div");
  item.className = "inline-error";
  item.setAttribute("role", "alert");
  item.textContent = text;
  chatMessages.append(item);
  scrollToLatest();
}

function addAssistantMessage(data) {
  const message = makeMessage("assistant", data.message || "I couldn't complete that request.");
  if (Array.isArray(data.results) && data.results.length) {
    const grid = document.createElement("div");
    grid.className = "result-grid";
    data.results.forEach((item) => {
      if (item.restaurant_name && item.price !== undefined) grid.append(renderDishCard(item));
      else if (item.name && item.price !== undefined && item.dish_id) grid.append(renderOrderLineCard(item));
      else if (item.name && item.id) grid.append(renderRestaurantCard(item));
      else if (item.name && item.dish_id) grid.append(renderOrderLineCard(item));
    });
    if (grid.childElementCount) message.content.append(grid);
  }
  if (data.cart) message.content.append(renderCart(data.cart));
  if (data.needs_confirmation) message.content.append(renderConfirmation());
  chatMessages.append(message.article);
  scrollToLatest();
}

function makeCard(type, title, subtitle, rating) {
  const card = document.createElement("article");
  card.className = "result-card";
  const top = document.createElement("div");
  top.className = "card-topline";
  const badge = document.createElement("span");
  badge.className = "card-type";
  badge.textContent = type;
  top.append(badge);
  if (rating !== undefined && rating !== null) {
    const rate = document.createElement("span");
    rate.className = "card-rating";
    rate.textContent = `★ ${Number(rating).toFixed(1)}`;
    top.append(rate);
  }
  const body = document.createElement("div");
  body.className = "card-body";
  const heading = document.createElement("h3");
  heading.textContent = title || "Menu item";
  const sub = document.createElement("p");
  sub.className = "card-subtitle";
  sub.textContent = subtitle || "";
  body.append(heading, sub);
  card.append(top, body);
  return { card, body };
}

function renderRestaurantCard(restaurant) {
  const subtitle = [restaurant.cuisine, restaurant.city].filter(Boolean).join(" · ");
  const { card, body } = makeCard("Restaurant", restaurant.name, subtitle, restaurant.rating);
  const details = document.createElement("p");
  details.className = "card-details";
  const status = document.createElement("span");
  status.textContent = restaurant.is_open ? "● Open now" : "Closed";
  const priceBand = document.createElement("span");
  priceBand.textContent = restaurant.price_band ? `${"₹".repeat(restaurant.price_band)} · price band` : "";
  details.append(status);
  if (priceBand.textContent) details.append(priceBand);
  if (restaurant.distance_km !== undefined) {
    const distance = document.createElement("span");
    distance.textContent = `${Number(restaurant.distance_km).toFixed(1)} km away`;
    details.append(distance);
  }
  if (restaurant.estimated_travel_minutes !== undefined) {
    const eta = document.createElement("span");
    eta.textContent = `~${restaurant.estimated_travel_minutes} min travel`;
    details.append(eta);
  }
  const button = document.createElement("button");
  button.type = "button";
  button.className = "card-button";
  button.textContent = "View menu →";
  button.addEventListener("click", () => sendMessage(`Show me the menu for restaurant ${restaurant.id} ${restaurant.name}`));
  body.append(details, button);
  return card;
}

function renderDishCard(dish) {
  const subtitle = `${dish.restaurant_name || "Restaurant"}${dish.veg_type ? ` · ${dish.veg_type}` : ""}`;
  const { card, body } = makeCard("Dish", dish.name, subtitle, dish.rating);
  const price = document.createElement("p");
  price.className = "card-price";
  price.textContent = formatRupees(dish.price);
  const details = document.createElement("p");
  details.className = "card-details";
  const prep = document.createElement("span");
  prep.textContent = `◷ ${dish.prep_minutes ?? "—"} min prep`;
  details.append(prep);
  if (dish.jain_friendly) {
    const jain = document.createElement("span");
    jain.textContent = "Jain-friendly";
    details.append(jain);
  }
  const allergens = document.createElement("p");
  allergens.className = "card-allergens";
  allergens.textContent = Array.isArray(dish.allergens) && dish.allergens.length
    ? `Contains: ${dish.allergens.join(", ")}`
    : "Allergens listed: none";
  const button = document.createElement("button");
  button.type = "button";
  button.className = "card-button";
  button.textContent = "＋ Add to cart";
  button.addEventListener("click", () => sendMessage(`Add dish ${dish.id} to my cart`));
  body.append(price, details, allergens, button);
  return card;
}

function renderOrderLineCard(item) {
  const { card, body } = makeCard("Order preview", item.name, `Quantity ${item.quantity ?? 1}`, null);
  const price = document.createElement("p");
  price.className = "card-price";
  price.textContent = formatRupees(item.item_total ?? (item.unit_price * item.quantity));
  body.append(price);
  return card;
}

function renderCart(cart) {
  const box = document.createElement("section");
  box.className = "cart-card";
  const heading = document.createElement("div");
  heading.className = "cart-heading";
  const title = document.createElement("b");
  title.textContent = "Your cart";
  const count = document.createElement("span");
  count.textContent = `${cart.item_count || 0} item${cart.item_count === 1 ? "" : "s"}`;
  heading.append(title, count);
  box.append(heading);
  if (Array.isArray(cart.items) && cart.items.length) {
    cart.items.forEach((item) => {
      const line = document.createElement("div");
      line.className = "cart-line";
      const name = document.createElement("span");
      name.textContent = `${item.quantity} × ${item.name}`;
      const total = document.createElement("span");
      total.textContent = formatRupees(item.item_total);
      line.append(name, total);
      box.append(line);
      if (item.is_allowed === false && item.validation_message) {
        const warning = document.createElement("p");
        warning.className = "cart-line-warning";
        warning.textContent = `Needs attention: ${item.validation_message}`;
        box.append(warning);
      }
    });
  } else {
    const empty = document.createElement("p");
    empty.className = "card-subtitle";
    empty.textContent = "Your cart is empty for now.";
    box.append(empty);
  }
  const total = document.createElement("div");
  total.className = "cart-total";
  const label = document.createElement("span");
  label.textContent = "Subtotal";
  const amount = document.createElement("span");
  amount.textContent = formatRupees(cart.subtotal);
  total.append(label, amount);
  box.append(total);
  if (cart.budget !== undefined && cart.budget !== null) {
    const budgetNote = document.createElement("p");
    budgetNote.className = cart.over_budget ? "cart-budget-note is-over" : "cart-budget-note";
    budgetNote.textContent = cart.over_budget
      ? `${formatRupees(Math.abs(cart.remaining_budget))} over your ${formatRupees(cart.budget)} budget`
      : `${formatRupees(cart.remaining_budget)} left in your ${formatRupees(cart.budget)} budget`;
    box.append(budgetNote);
  }
  return box;
}

function renderConfirmation() {
  const actions = document.createElement("div");
  actions.className = "confirmation-actions";
  const yes = document.createElement("button");
  yes.type = "button";
  yes.className = "confirm-button";
  yes.textContent = "Yes, confirm";
  yes.addEventListener("click", () => sendMessage("Yes, I confirm"));
  const no = document.createElement("button");
  no.type = "button";
  no.className = "decline-button";
  no.textContent = "No, cancel";
  no.addEventListener("click", () => sendMessage("No, cancel that"));
  actions.append(yes, no);
  return actions;
}

function scrollToLatest() {
  requestAnimationFrame(() => { chatMessages.scrollTop = chatMessages.scrollHeight; });
}

async function sendMessage(rawText) {
  const text = String(rawText || "").trim();
  if (!text || requestInFlight) return;
  addUserMessage(text);
  chatInput.value = "";
  chatInput.style.height = "auto";
  requestInFlight = true;
  sendButton.disabled = true;
  typingIndicator.hidden = false;
  scrollToLatest();
  const payload = { message: text, session_id: sessionId() };
  if (activeLocation) Object.assign(payload, activeLocation);
  try {
    const result = await api("/chat", { method: "POST", body: JSON.stringify(payload) });
    addAssistantMessage(result);
  } catch (error) {
    if (error.status === 401) {
      sessionStorage.removeItem(TOKEN_KEY);
      showAuth();
      showAuthError("Your session expired. Sign in again to continue.");
    } else {
      addErrorMessage(error.message || "Something went wrong. Please try again.");
    }
  } finally {
    requestInFlight = false;
    sendButton.disabled = false;
    typingIndicator.hidden = true;
    chatInput.focus({ preventScroll: true });
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage(chatInput.value);
});

chatInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

chatInput.addEventListener("input", () => {
  chatInput.style.height = "auto";
  chatInput.style.height = `${Math.min(chatInput.scrollHeight, 118)}px`;
});

document.querySelectorAll(".suggestion-chip").forEach((button) => {
  button.addEventListener("click", () => sendMessage(button.textContent));
});

document.querySelector("#clearChatButton").addEventListener("click", () => {
  localStorage.removeItem(sessionStorageKey());
  const welcome = chatMessages.querySelector(".welcome-message");
  chatMessages.replaceChildren(welcome);
  chatInput.focus();
});

locationButton.addEventListener("click", () => {
  if (!navigator.geolocation) {
    addErrorMessage("Location sharing isn’t available in this browser. You can still search by city.");
    return;
  }
  locationButton.disabled = true;
  document.querySelector("#locationTitle").textContent = "Finding your location…";
  navigator.geolocation.getCurrentPosition(
    (position) => {
      activeLocation = {
        latitude: position.coords.latitude,
        longitude: position.coords.longitude,
        radius_km: 10,
      };
      document.querySelector("#locationTitle").textContent = "Location ready";
      document.querySelector("#locationText").textContent = "Search within 10 km";
      locationNoticeText.textContent = "Nearby search is ready · within 10 km";
      locationNotice.hidden = false;
      locationButton.disabled = false;
    },
    (error) => {
      const reason = error.code === error.PERMISSION_DENIED
        ? "Location permission was declined. You can still search by city."
        : "Couldn’t get your location. Try again or search by city.";
      document.querySelector("#locationTitle").textContent = "Use my location";
      locationButton.disabled = false;
      addErrorMessage(reason);
    },
    { enableHighAccuracy: false, timeout: 10000, maximumAge: 60000 },
  );
});

function clearLocation() {
  activeLocation = null;
  locationNotice.hidden = true;
  document.querySelector("#locationTitle").textContent = "Use my location";
  document.querySelector("#locationText").textContent = "Find nearby places";
}

document.querySelector("#clearLocationButton").addEventListener("click", clearLocation);

if (token()) openApp();
else showAuth();
