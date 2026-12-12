#Requires -Version 5.1
param([switch]$RealBrowserHTTP)
# Run with Windows PowerShell 5.1 or PowerShell 7; no hardcoded Chromium path.
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
Write-Host 'AstroGraph P0 regression: accounts, upload, preflight, reports, events.'
python -m pytest -q tests/test_mission_rbac_20261011.py `
  tests/test_mission_spaces.py `
  tests/test_mission_planning.py `
  tests/test_check_mission_services.py `
  tests/test_report_chat.py `
  tests/test_mission_console_integration.py `
  tests/test_command_center_overview_20261011.py `
  tests/test_manual_report_review_workflow.py `
  tests/ui/test_mission_offline_bridge_20261011.py `
  tests/ui/test_command_center_e2e_20261011.py
if ($LASTEXITCODE -ne 0) { throw 'P0 regression failed. Preserve the pytest log.' }
if ($RealBrowserHTTP) {
  Write-Host 'Running native Windows Chromium HTTP tests.'
  python -m pytest -q tests/ui/test_mission_real_http_20261011.py `
    tests/ui/test_mission_inputs.py `
    tests/ui/test_mission_chat.py `
    tests/ui/test_mission_evidence.py `
    tests/ui/test_mission_model_http.py `
    tests/ui/test_mission_workspace.py `
    tests/ui/test_mission_phase_two.py `
    tests/ui/test_mission_phase_three.py `
    tests/ui/test_mission_planning.py `
    tests/ui/test_mission_registry.py `
    tests/ui/test_mission_collaboration.py `
    tests/ui/test_mission_workflow.py `
    tests/ui/test_mission_board.py `
    tests/ui/test_mission_live_chat.py `
    tests/ui/test_mission_plan.py `
    tests/ui/test_mission_guide.py `
    tests/ui/test_mission_canvas.py `
    tests/ui/test_mission_modes.py `
    tests/ui/test_mission_report_navigation.py `
    tests/ui/test_mission_tools.py `
    tests/ui/test_mission_plugins.py `
    tests/ui/test_mission_live.py `
    tests/ui/test_event_center_v2_20261011.py `
    tests/ui/test_p4_account_workflow_browser.py `
    tests/ui/test_p4_citation_source_contract.py
  if ($LASTEXITCODE -ne 0) { throw 'Native Chromium HTTP tests failed.' }
}
