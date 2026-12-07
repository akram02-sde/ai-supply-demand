// Power BI Power Query (M) script to ingest live Inventory, Forecasts, and Auto-Reorder POs
// Usage in Power BI Desktop: Get Data -> Blank Query -> Advanced Editor -> Paste this script.

let
    BaseUrl = "http://127.0.0.1:8000",

    LoadCsv = (Endpoint as text) as table =>
        let
            Source = Csv.Document(
                Web.Contents(BaseUrl & Endpoint),
                [Delimiter=",", Encoding=65001, QuoteStyle=QuoteStyle.Csv]
            ),
            PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars=true])
        in
            PromotedHeaders,

    InventoryHealth = LoadCsv("/api/v1/bi/export/inventory"),
    DemandForecasts = LoadCsv("/api/v1/bi/export/forecasts?horizon_weeks=12"),
    PurchaseOrders  = LoadCsv("/api/v1/bi/export/reorders")
in
    // Return InventoryHealth by default; duplicate query and swap to DemandForecasts or PurchaseOrders
    InventoryHealth
