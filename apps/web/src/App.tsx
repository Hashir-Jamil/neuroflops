import { useState } from "react";

import { AuditEventsPage } from "./pages/AuditEventsPage";
import { ComparisonPage } from "./pages/ComparisonPage";
import { ExperimentsPage } from "./pages/ExperimentsPage";
import { FederatedRoundsPage } from "./pages/FederatedRoundsPage";
import { PromotionDecisionPage } from "./pages/PromotionDecisionPage";

type Tab = "comparison" | "rounds" | "promotion" | "audit";

export default function App() {
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [activeTab, setActiveTab] = useState<Tab>("comparison");

  return (
      <main className="app-shell">
        <header className="app-header">
          <div>
            <p className="eyebrow">NeuroFL Ops</p>
            <h1>Federated MLOps Dashboard</h1>
            <p>
              Read-only dashboard for synthetic federated learning experiments,
              promotion decisions, and audit events.
            </p>
          </div>
        </header>

        <div className="layout">
          <aside>
            <ExperimentsPage
                selectedRunId={selectedRunId}
                onSelectRun={setSelectedRunId}
            />
          </aside>

          <section className="content">
            {!selectedRunId ? (
                <div className="empty-state">
                  Select an experiment run to view comparison metrics, FL rounds,
                  promotion decisions, and audit events.
                </div>
            ) : (
                <>
                  <div className="tabs">
                    <button
                        className={activeTab === "comparison" ? "active" : ""}
                        onClick={() => setActiveTab("comparison")}
                    >
                      Comparison
                    </button>
                    <button
                        className={activeTab === "rounds" ? "active" : ""}
                        onClick={() => setActiveTab("rounds")}
                    >
                      Federated rounds
                    </button>
                    <button
                        className={activeTab === "promotion" ? "active" : ""}
                        onClick={() => setActiveTab("promotion")}
                    >
                      Promotion
                    </button>
                    <button
                        className={activeTab === "audit" ? "active" : ""}
                        onClick={() => setActiveTab("audit")}
                    >
                      Audit log
                    </button>
                  </div>

                  {activeTab === "comparison" && (
                      <ComparisonPage runId={selectedRunId} />
                  )}
                  {activeTab === "rounds" && (
                      <FederatedRoundsPage runId={selectedRunId} />
                  )}
                  {activeTab === "promotion" && (
                      <PromotionDecisionPage runId={selectedRunId} />
                  )}
                  {activeTab === "audit" && <AuditEventsPage runId={selectedRunId} />}
                </>
            )}
          </section>
        </div>
      </main>
  );
}