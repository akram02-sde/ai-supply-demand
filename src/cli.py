"""Command-line interface for training models, generating forecasts, running auto-reorder, and serving the API."""

from __future__ import annotations

import argparse
import json

import uvicorn

from src.api.service import SupplyPlanningService


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="supply-ai",
        description="AI-Driven Demand Forecasting & Automated Supply Planning CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    train_p = sub.add_parser("train", help="Backtest and train forecasting models for all SKUs")
    train_p.add_argument("--validation-weeks", type=int, default=12)
    train_p.add_argument("--no-darts", action="store_true")

    fc_p = sub.add_parser("forecast", help="Forecast demand for a specific SKU")
    fc_p.add_argument("--sku", required=True, help="e.g. STR01-DEPT92")
    fc_p.add_argument("--horizon", type=int, default=8)
    fc_p.add_argument("--model", default="auto")

    ro_p = sub.add_parser("reorder", help="Evaluate all SKUs and trigger automatic Purchase Orders")
    ro_p.add_argument("--horizon", type=int, default=8)
    ro_p.add_argument("--dry-run", action="store_true")

    srv_p = sub.add_parser("serve", help="Start FastAPI server and interactive dashboard")
    srv_p.add_argument("--host", default="127.0.0.1")
    srv_p.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()

    if args.command == "serve":
        uvicorn.run("src.api.main:app", host=args.host, port=args.port, reload=False)
        return

    svc = SupplyPlanningService(auto_bootstrap=(args.command != "train"))

    if args.command == "train":
        res = svc.train(validation_weeks=args.validation_weeks, include_darts=not args.no_darts)
        print(json.dumps(res, indent=2))
    elif args.command == "forecast":
        fc, assessment = svc.forecast_sku(args.sku, horizon_weeks=args.horizon, model_name=args.model)
        print(
            json.dumps(
                {
                    "sku_id": fc.sku_id,
                    "model": fc.model_name,
                    "backend": fc.backend,
                    "metrics": fc.backtest_metrics,
                    "forecast": [vars(p) for p in fc.points],
                    "inventory_assessment": assessment.to_dict(),
                },
                indent=2,
            )
        )
    elif args.command == "reorder":
        assessments, orders = svc.evaluate_all_skus(
            horizon_weeks=args.horizon,
            auto_trigger=not args.dry_run,
        )
        print(
            json.dumps(
                {
                    "evaluated_skus": len(assessments),
                    "triggered_skus": sum(1 for a in assessments if a.reorder_triggered),
                    "created_orders": [o.to_dict() for o in orders],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
