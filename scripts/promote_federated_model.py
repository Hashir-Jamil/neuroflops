from pathlib import Path

from ml.registry.model_promotion import PromotionPolicy, promote_federated_model


def main() -> None:
    project_root = Path.cwd()

    policy = PromotionPolicy(
        min_federated_f1=0.75,
        min_site_f1=0.65,
        min_improvement_over_local_weighted_f1=0.00,
        max_site_f1_drop_vs_local=0.10,
    )

    decision = promote_federated_model(
        project_root=project_root,
        policy=policy,
    )

    print(f"Promotion status: {decision.status}")

    for reason in decision.reasons:
        print(f"- {reason}")

    if decision.registry_record:
        print(f"Approved model: {decision.registry_record['approved_model_path']}")


if __name__ == "__main__":
    main()

