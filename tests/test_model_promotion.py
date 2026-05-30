from ml.registry.model_promotion import (
    PromotionPolicy,
    evaluate_promotion_policy,
)


def make_report_payload(
        federated_f1: float = 0.86,
        local_weighted_f1: float = 0.80,
        site_a_federated_f1: float = 0.85,
        site_a_local_f1: float = 0.80,
) -> dict:
    return {
        "summaries": {
            "federated": {
                "metrics": {
                    "val_accuracy": federated_f1,
                    "val_precision": federated_f1,
                    "val_recall": federated_f1,
                    "val_f1": federated_f1,
                    "val_loss": 0.25,
                },
                "metadata": {
                    "site_metrics": [
                        {
                            "site_id": "site_a",
                            "num_val_examples": 20,
                            "val_accuracy": site_a_federated_f1,
                            "val_precision": site_a_federated_f1,
                            "val_recall": site_a_federated_f1,
                            "val_f1": site_a_federated_f1,
                            "val_loss": 0.30,
                        }
                    ]
                },
            },
            "local_only": {
                "metrics": {
                    "weighted_val_accuracy": local_weighted_f1,
                    "weighted_val_precision": local_weighted_f1,
                    "weighted_val_recall": local_weighted_f1,
                    "weighted_val_f1": local_weighted_f1,
                    "weighted_val_loss": 0.35,
                },
                "metadata": {
                    "sites": [
                        {
                            "site_id": "site_a",
                            "num_samples": 100,
                            "num_control": 50,
                            "num_dementia": 50,
                            "metrics": {
                                "val_accuracy": site_a_local_f1,
                                "val_precision": site_a_local_f1,
                                "val_recall": site_a_local_f1,
                                "val_f1": site_a_local_f1,
                                "val_loss": 0.35,
                            },
                        }
                    ]
                },
            },
        }
    }


def test_promotion_policy_approves_good_federated_model() -> None:
    report_payload = make_report_payload()

    decision = evaluate_promotion_policy(
        report_payload=report_payload,
        policy=PromotionPolicy(
            min_federated_f1=0.75,
            min_site_f1=0.65,
            min_improvement_over_local_weighted_f1=0.00,
            max_site_f1_drop_vs_local=0.10,
        ),
    )

    assert decision.approved is True
    assert decision.status == "approved"


def test_promotion_policy_rejects_low_global_f1() -> None:
    report_payload = make_report_payload(federated_f1=0.60)

    decision = evaluate_promotion_policy(
        report_payload=report_payload,
        policy=PromotionPolicy(
            min_federated_f1=0.75,
            min_site_f1=0.65,
            min_improvement_over_local_weighted_f1=0.00,
            max_site_f1_drop_vs_local=0.10,
        ),
    )

    assert decision.approved is False
    assert decision.status == "rejected"
    assert any("below minimum" in reason for reason in decision.reasons)


def test_promotion_policy_rejects_site_regression() -> None:
    report_payload = make_report_payload(
        federated_f1=0.86,
        local_weighted_f1=0.80,
        site_a_federated_f1=0.60,
        site_a_local_f1=0.82,
    )

    decision = evaluate_promotion_policy(
        report_payload=report_payload,
        policy=PromotionPolicy(
            min_federated_f1=0.75,
            min_site_f1=0.65,
            min_improvement_over_local_weighted_f1=0.00,
            max_site_f1_drop_vs_local=0.10,
        ),
    )

    assert decision.approved is False
    assert decision.status == "rejected"
    assert any("dropped" in reason for reason in decision.reasons)

