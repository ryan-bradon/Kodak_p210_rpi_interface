#!/usr/bin/env python3
"""
Discover Bluetooth services on the Kodak P210-R printer.
Run this first to find the RFCOMM channel number before trying to print.

Usage:
    python3 discover.py
    python3 discover.py --mac 90:E5:B1:A2:47:A2
"""

import subprocess
import sys
import asyncio
import argparse

PRINTER_MAC = "90:E5:B1:A2:47:A2"

# UUIDs observed in bugreport from the Kodak app (com.prinics.kodak.photoprinter)
PRINICS_RFCOMM_UUID = "a49eb41e-cb06-495c-9f4f-bb80a90cdf00"
SPP_UUID            = "00001101-0000-1000-8000-00805f9b34fb"
OBEX_OPP_UUID       = "00001105-0000-1000-8000-00805f9b34fb"
BLE_SERVICE_UUID    = "dd7c2f35-c805-4a4b-be88-0c20cb04c9f3"


def sdp_browse(mac: str) -> None:
    """Use sdptool to list all SDP records on the printer."""
    print(f"\n=== SDP browse on {mac} ===")
    result = subprocess.run(
        ["sdptool", "browse", "--tree", mac],
        capture_output=True, text=True, timeout=30
    )
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print("stderr:", result.stderr[:500])


def sdp_search(mac: str, uuid: str, label: str) -> None:
    """Search SDP for a specific UUID and report the RFCOMM channel if found."""
    print(f"\n=== SDP search: {label} ({uuid}) ===")
    result = subprocess.run(
        ["sdptool", "search", "--bdaddr", mac, uuid],
        capture_output=True, text=True, timeout=15
    )
    output = result.stdout + result.stderr
    print(output[:1000] if output else "(no output)")

    # Try to extract RFCOMM channel from output
    for line in output.splitlines():
        if "Channel" in line or "RFCOMM" in line:
            print(f"  *** Found: {line.strip()} ***")


async def ble_scan(mac: str) -> None:
    """Scan for BLE advertisements and GATT services from the printer."""
    from bleak import BleakClient, BleakScanner
    print(f"\n=== BLE scan for {mac} ===")

    # Try direct connection first
    print("Attempting BLE GATT connection...")
    try:
        async with BleakClient(mac, timeout=10.0) as client:
            print(f"Connected (BLE): {client.is_connected}")
            print("\nGATT services:")
            for service in client.services:
                print(f"  Service: {service.uuid}  ({service.description})")
                for char in service.characteristics:
                    props = ",".join(char.properties)
                    print(f"    Char: {char.uuid}  props=[{props}]")
                    for desc in char.descriptors:
                        print(f"      Desc: {desc.uuid}")
    except Exception as e:
        print(f"BLE connection failed: {e}")
        print("Trying passive BLE advertisement scan (5 seconds)...")
        devices = await BleakScanner.discover(timeout=5.0)
        for d in devices:
            if d.address.upper() == mac.upper():
                print(f"Found via scan: {d.name}  RSSI={d.rssi}")
                if d.metadata.get("uuids"):
                    print(f"  Advertised UUIDs: {d.metadata['uuids']}")
                break
        else:
            print("  Printer not found in BLE scan (may be classic BT only or not advertising)")


def main():
    parser = argparse.ArgumentParser(description="Discover Kodak P210-R BT services")
    parser.add_argument("--mac", default=PRINTER_MAC, help="Printer MAC address")
    parser.add_argument("--ble-only", action="store_true")
    parser.add_argument("--classic-only", action="store_true")
    args = parser.parse_args()

    mac = args.mac.upper()
    print(f"Target: {mac}")
    print(f"Known UUIDs:")
    print(f"  Prinics RFCOMM : {PRINICS_RFCOMM_UUID}")
    print(f"  SPP            : {SPP_UUID}")
    print(f"  BLE service    : {BLE_SERVICE_UUID}")

    if not args.ble_only:
        try:
            sdp_browse(mac)
        except subprocess.TimeoutExpired:
            print("sdptool browse timed out")
        except FileNotFoundError:
            print("sdptool not found — install bluez-tools")

        for uuid, label in [
            (PRINICS_RFCOMM_UUID, "Prinics proprietary"),
            (SPP_UUID, "Serial Port Profile"),
            (OBEX_OPP_UUID, "OBEX Object Push"),
        ]:
            try:
                sdp_search(mac, uuid, label)
            except subprocess.TimeoutExpired:
                print(f"  search timed out for {label}")

    if not args.classic_only:
        asyncio.run(ble_scan(mac))


if __name__ == "__main__":
    main()
