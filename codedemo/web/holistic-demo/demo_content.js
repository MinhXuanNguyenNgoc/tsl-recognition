const resultNode = document.getElementById("recognitionOverlayText");
const largeTextNode = document.getElementById("demoLargeText");
const visualNode = document.getElementById("demoVisual");
const contentLabelNode = document.getElementById("demoContentLabel");
const TEST_RESULT_TEXT = "HOW_TO_GO_TAIPEI_101_STATION";

const COMPONENTS = {
  idle: {
    label: "Live response",
    text: "Start signing to see the demo response.",
    render() {
      return `
        <div class="demo-placeholder">
          <img class="demo-logo" src="assets/MiTAC_logo.svg.png" alt="MiTAC" />
        </div>
      `;
    },
  },
  routeTaipei101: {
    label: "Navigation",
    text: "How to go to Taipei 101 Station",
    render() {
      return `
        <figure class="demo-asset-card">
          <img
            class="demo-asset-image demo-asset-image--route"
            src="assets/101_route.svg"
            alt="Route map to Taipei 101 Station"
          />
        </figure>
      `;
    },
  },
  restroomLocation: {
    label: "Facility",
    text: "Where is the restroom?",
    render() {
      return `
        <figure class="demo-asset-card">
          <img
            class="demo-asset-image demo-asset-image--route"
            src="assets/wc_location.svg"
            alt="Restroom location map"
          />
        </figure>
      `;
    },
  },
  lostPhoneQr: {
    label: "Support",
    text: "My phone is lost",
    render() {
      return `
        <figure class="demo-asset-card">
          <img
            class="demo-asset-image demo-asset-image--qr"
            src="assets/lost_qr.svg"
            alt="Lost phone support QR code"
          />
        </figure>
      `;
    },
  },
  stationExitQr: {
    label: "Support",
    text: "I can't exit the station",
    render() {
      return `
        <figure class="demo-asset-card">
          <img
            class="demo-asset-image demo-asset-image--qr"
            src="assets/line_qr.svg"
            alt="Station exit support QR code"
          />
        </figure>
      `;
    },
  },
  text: {
    label: "Live response",
    text: "",
    render() {
      return `
        <div class="demo-placeholder">
          <svg viewBox="0 0 240 160" role="img" aria-label="Live response">
            <rect x="20" y="28" width="200" height="104" rx="18" />
            <path d="M72 82h58m-20-20 20 20-20 20" />
            <circle cx="166" cy="82" r="22" />
          </svg>
        </div>
      `;
    },
  },
};

const CONTENT_BY_RESULT = [
  {
    component: "routeTaipei101",
    pattern: /HOW_TO_GO_TAIPEI_101_STATION|TAIPEI\s*101|101\s*STATION|台北101|怎麼去台北/i,
  },
  {
    component: "restroomLocation",
    // ASL POC: 'potty' (kids word for toilet) and 'where' both trigger restroom scene
    pattern: /WHERE_IS_THE_RESTROOM|RESTROOM|WC|TOILET|\bPOTTY\b|\bWHERE\b|廁所/i,
  },
  {
    component: "lostPhoneQr",
    // ASL POC: 'callonphone' (phone gesture) triggers lost-phone scene
    pattern: /MY_PHONE_LOST|PHONE\s*LOST|LOST\s*PHONE|\bCALLONPHONE\b|手機不見/i,
  },
  {
    component: "stationExitQr",
    pattern: /CANT_EXIT_THE_STATION|CAN'?T\s*EXIT\s*(THE\s*)?STATION|STATION\s*EXIT|出不了站/i,
  },
];

function getDemoContent(resultText) {
  const normalized = String(resultText || "").trim();
  if (!normalized || normalized === "Waiting") {
    return COMPONENTS.idle;
  }

  const matched = CONTENT_BY_RESULT.find((item) => item.pattern.test(normalized));
  if (matched) {
    return COMPONENTS[matched.component] ?? COMPONENTS.text;
  }

  return {
    ...COMPONENTS.text,
    text: normalized,
  };
}

function updateDemoContent() {
  const content = getDemoContent(resultNode?.textContent);
  if (contentLabelNode) {
    contentLabelNode.textContent = content.label;
  }
  largeTextNode.textContent = content.text;
  visualNode.innerHTML = content.render();
}

if (resultNode && largeTextNode && visualNode) {
  if (resultNode.textContent.trim() === "Waiting") {
    resultNode.textContent = TEST_RESULT_TEXT;
  }
  updateDemoContent();
  new MutationObserver(updateDemoContent).observe(resultNode, {
    characterData: true,
    childList: true,
    subtree: true,
  });
}
