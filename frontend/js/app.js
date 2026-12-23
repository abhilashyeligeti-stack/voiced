// ============================================
// VOICED FRONTEND APPLICATION
// Stage 18 - Frontend
// ============================================

const API_BASE = "";


// ============================================
// SAFE VALUE
// ============================================

function safeValue(value, fallback) {
    if (value === null || value === undefined) {
        return fallback;
    }

    return value;
}


// ============================================
// PAGE NAVIGATION
// ============================================

const navItems = document.querySelectorAll(".nav-item");
const pageSections = document.querySelectorAll(".page-section");

const pageTitles = {
    dashboard: "Security Dashboard",
    detection: "Voice Detection",
    analytics: "Detection Analytics",
    security: "Security Intelligence",
    threats: "Threat Intelligence",
    attacks: "Attack Resistance",
    history: "Security Event History"
};

const pageSubtitles = {
    dashboard: "Real-time AI voice detection and security intelligence",
    detection: "Analyze a voice sample using the VOICED CNN model",
    analytics: "Detection statistics and model confidence",
    security: "Security engine status and event intelligence",
    threats: "Synthetic voice threat analysis",
    attacks: "Controlled robustness and attack resistance results",
    history: "Complete VOICED security event log"
};

navItems.forEach(function(item) {

    item.addEventListener("click", function() {

        const sectionName = item.dataset.section;

        navItems.forEach(function(nav) {
            nav.classList.remove("active");
        });

        item.classList.add("active");

        pageSections.forEach(function(section) {
            section.classList.remove("active");
        });

        const selectedSection =
            document.getElementById(sectionName);

        if (selectedSection) {
            selectedSection.classList.add("active");
        }

        const pageTitle =
            document.getElementById("page-title");

        const pageSubtitle =
            document.getElementById("page-subtitle");

        if (pageTitle) {
            pageTitle.textContent =
                safeValue(
                    pageTitles[sectionName],
                    "VOICED"
                );
        }

        if (pageSubtitle) {
            pageSubtitle.textContent =
                safeValue(
                    pageSubtitles[sectionName],
                    ""
                );
        }

    });

});


// ============================================
// HELPER FUNCTIONS
// ============================================

function formatPercentage(value) {

    const number = Number(value);

    if (Number.isNaN(number)) {
        return "0%";
    }

    return number.toFixed(2) + "%";
}


function setText(id, value) {

    const element =
        document.getElementById(id);

    if (!element) {
        return;
    }

    element.textContent = value;
}


function setWidth(id, value) {

    const element =
        document.getElementById(id);

    if (!element) {
        return;
    }

    const number = Number(value);

    if (Number.isNaN(number)) {
        element.style.width = "0%";
        return;
    }

    element.style.width =
        Math.max(
            0,
            Math.min(100, number)
        ) + "%";
}


// ============================================
// DASHBOARD
// ============================================

async function loadDashboard() {

    try {

        const response =
            await fetch(
                API_BASE + "/api/dashboard"
            );

        if (!response.ok) {

            throw new Error(
                "Server returned " +
                response.status
            );

        }

        const data =
            await response.json();

        updateDashboard(data);

        showBackendOnline();

    } catch (error) {

        console.error(
            "Dashboard loading error:",
            error
        );

        showBackendOffline();

    }

}


// ============================================
// UPDATE DASHBOARD
// ============================================

function updateDashboard(data) {

    if (!data) {
        return;
    }


    setText(
        "total-events",
        safeValue(data.total_events, 0)
    );

    setText(
        "real-events",
        safeValue(data.real_events, 0)
    );

    setText(
        "synthetic-events",
        safeValue(data.synthetic_events, 0)
    );

    setText(
        "average-confidence",
        formatPercentage(
            safeValue(
                data.average_confidence,
                0
            )
        )
    );


    const latest =
        safeValue(
            data.latest_event,
            null
        );

    if (latest) {
        updateCurrentDetection(latest);
    }


    setText(
        "critical-events",
        safeValue(data.critical_events, 0)
    );

    setText(
        "high-events",
        safeValue(data.high_events, 0)
    );

    setText(
        "medium-events",
        safeValue(data.medium_events, 0)
    );

    setText(
        "ai-percentage",
        formatPercentage(
            safeValue(
                data.synthetic_percentage,
                0
            )
        )
    );


    const realPercentage =
        Number(
            safeValue(
                data.real_percentage,
                0
            )
        );

    const syntheticPercentage =
        Number(
            safeValue(
                data.synthetic_percentage,
                0
            )
        );


    setText(
        "real-percentage",
        formatPercentage(realPercentage)
    );

    setText(
        "synthetic-percentage",
        formatPercentage(syntheticPercentage)
    );

    setWidth(
        "real-bar",
        realPercentage
    );

    setWidth(
        "synthetic-bar",
        syntheticPercentage
    );

    setText(
        "analytics-confidence",
        formatPercentage(
            safeValue(
                data.average_confidence,
                0
            )
        )
    );


    setText(
        "security-status",
        safeValue(
            data.threat_status,
            "NORMAL"
        )
    );

    setText(
        "security-recommendation",
        safeValue(
            data.recommendation,
            "System operating normally."
        )
    );


    setText(
        "high-confidence-ai",
        safeValue(
            data.high_confidence_ai,
            0
        )
    );

    setText(
        "recent-synthetic",
        safeValue(
            data.recent_synthetic,
            0
        )
    );

    setText(
        "threat-critical",
        safeValue(
            data.critical_events,
            0
        )
    );


    const attackResistance =
        safeValue(
            data.attack_resistance,
            null
        );

    if (attackResistance) {

        setText(
            "attack-percentage",
            formatPercentage(
                safeValue(
                    attackResistance.percentage,
                    0
                )
            )
        );

        setText(
            "attack-passed",
            safeValue(
                attackResistance.passed,
                0
            )
        );

        setText(
            "attack-total",
            safeValue(
                attackResistance.total,
                0
            )
        );

    }


    if (Array.isArray(data.events)) {

        updateHistoryTable(
            data.events
        );

    }

}


// ============================================
// CURRENT DETECTION
// ============================================

function updateCurrentDetection(event) {

    const prediction =
        String(
            safeValue(
                event.prediction,
                "WAITING"
            )
        ).toUpperCase();

    const confidence =
        Number(
            safeValue(
                event.confidence,
                0
            )
        );

    const risk =
        String(
            safeValue(
                event.risk_level,
                "NORMAL"
            )
        ).toUpperCase();


    setText(
        "current-prediction",
        prediction
    );

    setText(
        "current-confidence",
        formatPercentage(confidence)
    );

    setText(
        "current-risk",
        risk
    );

    setWidth(
        "confidence-bar",
        confidence
    );


    const riskDescription =
        document.getElementById(
            "risk-description"
        );


    if (riskDescription) {

        if (risk === "CRITICAL") {

            riskDescription.textContent =
                "High-confidence synthetic voice detected.";

        } else if (risk === "HIGH") {

            riskDescription.textContent =
                "Potential voice-security concern detected.";

        } else if (risk === "MEDIUM") {

            riskDescription.textContent =
                "Voice requires additional verification.";

        } else {

            riskDescription.textContent =
                "No current security concern.";

        }

    }


    colorPrediction(
        "current-prediction",
        prediction
    );

    colorRisk(
        "current-risk",
        risk
    );

}


// ============================================
// PREDICTION COLORS
// ============================================

function colorPrediction(elementId, prediction) {

    const element =
        document.getElementById(elementId);

    if (!element) {
        return;
    }

    element.classList.remove(
        "prediction-real",
        "prediction-synthetic"
    );


    if (prediction === "REAL") {

        element.classList.add(
            "prediction-real"
        );

    } else if (prediction === "SYNTHETIC") {

        element.classList.add(
            "prediction-synthetic"
        );

    }

}


// ============================================
// RISK COLORS
// ============================================

function colorRisk(elementId, risk) {

    const element =
        document.getElementById(elementId);

    if (!element) {
        return;
    }

    element.classList.remove(
        "risk-critical",
        "risk-high",
        "risk-medium",
        "risk-low"
    );


    switch (risk) {

        case "CRITICAL":

            element.classList.add(
                "risk-critical"
            );

            break;

        case "HIGH":

            element.classList.add(
                "risk-high"
            );

            break;

        case "MEDIUM":

            element.classList.add(
                "risk-medium"
            );

            break;

        case "LOW":

        case "NORMAL":

            element.classList.add(
                "risk-low"
            );

            break;

    }

}


// ============================================
// HISTORY TABLE
// ============================================

function updateHistoryTable(events) {

    const table =
        document.getElementById(
            "history-table"
        );

    if (!table) {
        return;
    }


    if (!events ||
        events.length === 0
    ) {

        table.innerHTML = `
            <tr>
                <td colspan="6">
                    No security events recorded yet.
                </td>
            </tr>
        `;

        return;

    }


    table.innerHTML = "";


    events.forEach(function(event) {

        const row =
            document.createElement("tr");


        const prediction =
            String(
                safeValue(
                    event.prediction,
                    "UNKNOWN"
                )
            ).toUpperCase();


        const risk =
            String(
                safeValue(
                    event.risk_level,
                    "UNKNOWN"
                )
            ).toUpperCase();


        let predictionClass = "";

        if (prediction === "REAL") {

            predictionClass =
                "prediction-real";

        } else if (prediction === "SYNTHETIC") {

            predictionClass =
                "prediction-synthetic";

        }


        let riskClass = "";

        if (risk === "CRITICAL") {

            riskClass =
                "risk-critical";

        } else if (risk === "HIGH") {

            riskClass =
                "risk-high";

        } else if (risk === "MEDIUM") {

            riskClass =
                "risk-medium";

        } else {

            riskClass =
                "risk-low";

        }


        row.innerHTML = `

            <td>
                ${escapeHTML(
                    safeValue(
                        event.event_id,
                        "-"
                    )
                )}
            </td>

            <td>
                ${escapeHTML(
                    safeValue(
                        event.date,
                        "-"
                    )
                )}
            </td>

            <td>
                ${escapeHTML(
                    safeValue(
                        event.time,
                        "-"
                    )
                )}
            </td>

            <td class="${predictionClass}">
                ${escapeHTML(prediction)}
            </td>

            <td>
                ${formatPercentage(
                    safeValue(
                        event.confidence,
                        0
                    )
                )}
            </td>

            <td class="${riskClass}">
                ${escapeHTML(risk)}
            </td>

        `;


        table.appendChild(row);

    });

}


// ============================================
// HTML SAFETY
// ============================================

function escapeHTML(value) {

    const text =
        String(value);

    return text
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;")
        .replaceAll("'", "&#039;");

}


// ============================================
// BACKEND ONLINE
// ============================================

function showBackendOnline() {

    const connection =
        document.querySelector(
            ".connection"
        );

    if (connection) {

        connection.innerHTML =
            `
            <span class="status-dot"></span>
            System Online
            `;

    }

}


// ============================================
// BACKEND OFFLINE
// ============================================

function showBackendOffline() {

    const connection =
        document.querySelector(
            ".connection"
        );

    if (connection) {

        connection.innerHTML =
            `
            <span
                class="status-dot"
                style="
                    background:#ff4d67;
                    box-shadow:0 0 9px #ff4d67;
                ">
            </span>
            Backend Offline
            `;

    }

}


// ============================================
// DETECTION BUTTONS
// ============================================

const startDetectionButton =
    document.getElementById(
        "start-detection"
    );

const detectButton =
    document.getElementById(
        "detect-btn"
    );


if (startDetectionButton) {

    startDetectionButton.addEventListener(
        "click",
        startDetection
    );

}


if (detectButton) {

    detectButton.addEventListener(
        "click",
        startDetection
    );

}


// ============================================
// START DETECTION
// ============================================

async function startDetection() {

    const buttons = [
        startDetectionButton,
        detectButton
    ];


    buttons.forEach(function(button) {

        if (button) {

            button.disabled = true;

            button.style.opacity = "0.6";

            button.style.cursor =
                "not-allowed";

        }

    });


    setText(
        "recording-status",
        "Recording voice sample..."
    );

    setText(
        "live-prediction",
        "RECORDING"
    );

    setText(
        "live-confidence",
        "..."
    );

    setText(
        "live-risk",
        "ANALYZING"
    );


    try {

        const response =
            await fetch(
                API_BASE + "/api/detect", {
                    method: "POST"
                }
            );


        if (!response.ok) {

            throw new Error(
                "Detection server returned " +
                response.status
            );

        }


        const result =
            await response.json();


        if (!result.success) {

            throw new Error(
                safeValue(
                    result.error,
                    "Detection failed."
                )
            );

        }


        const prediction =
            String(
                safeValue(
                    result.prediction,
                    "UNKNOWN"
                )
            ).toUpperCase();


        const confidence =
            Number(
                safeValue(
                    result.confidence,
                    0
                )
            );


        const risk =
            String(
                safeValue(
                    result.risk_level,
                    "NORMAL"
                )
            ).toUpperCase();


        setText(
            "recording-status",
            "Detection completed"
        );

        setText(
            "live-prediction",
            prediction
        );

        setText(
            "live-confidence",
            formatPercentage(confidence)
        );

        setText(
            "live-risk",
            risk
        );


        colorPrediction(
            "live-prediction",
            prediction
        );

        colorRisk(
            "live-risk",
            risk
        );


        updateCurrentDetection({

            prediction: prediction,

            confidence: confidence,

            risk_level: risk

        });


        await loadDashboard();


    } catch (error) {

        console.error(
            "Detection error:",
            error
        );


        setText(
            "recording-status",
            "Detection failed"
        );

        setText(
            "live-prediction",
            "ERROR"
        );

        setText(
            "live-confidence",
            "0%"
        );

        setText(
            "live-risk",
            "ERROR"
        );


        alert(
            "VOICED detection failed.\n\n" +
            error.message
        );


    } finally {

        buttons.forEach(function(button) {

            if (button) {

                button.disabled = false;

                button.style.opacity = "1";

                button.style.cursor =
                    "pointer";

            }

        });

    }

}


// ============================================
// REFRESH BUTTON
// ============================================

const refreshButton =
    document.getElementById(
        "refresh-btn"
    );


if (refreshButton) {

    refreshButton.addEventListener(
        "click",
        async function() {

            refreshButton.disabled =
                true;

            refreshButton.textContent =
                "Loading...";


            await loadDashboard();


            refreshButton.disabled =
                false;

            refreshButton.textContent =
                "Refresh";

        }
    );

}


// ============================================
// INITIAL LOAD
// ============================================

document.addEventListener(
    "DOMContentLoaded",
    function() {

        loadDashboard();

    }
);