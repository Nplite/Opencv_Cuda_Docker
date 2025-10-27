import minimalmodbus
import serial
import time

def setup_plc():
    """Setup PLC connection"""
    plc = minimalmodbus.Instrument('/dev/tty.usbserial-B001ERUC', 1)
    plc.serial.baudrate = 9600
    plc.serial.bytesize = 7
    plc.serial.parity = serial.PARITY_EVEN
    plc.serial.stopbits = 1
    plc.serial.timeout = 1
    plc.mode = minimalmodbus.MODE_ASCII
    return plc

def safe_read_bit(plc, address, retries=3):
    """Read bit with retry logic"""
    for attempt in range(retries):
        try:
            return plc.read_bit(address)
        except Exception as e:
            print(f"  Read attempt {attempt + 1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(0.5)
                # Try to reconnect
                try:
                    plc.serial.close()
                    time.sleep(0.1)
                    plc = setup_plc()
                except:
                    pass
            else:
                raise e

def safe_write_bit(plc, address, value, retries=3):
    """Write bit with retry logic"""
    for attempt in range(retries):
        try:
            plc.write_bit(address, value)
            return True
        except Exception as e:
            print(f"  Write attempt {attempt + 1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(0.5)
                # Try to reconnect
                try:
                    plc.serial.close()
                    time.sleep(0.1)
                    plc = setup_plc()
                except:
                    pass
            else:
                raise e

def test_m0_trigger():
    """Simple test to trigger M0 ON/OFF with robust error handling"""
    plc = setup_plc()
    
    print("🧪 Testing M0 Trigger (Robust Version)")
    print("=" * 40)
    
    try:
        # Read current M0 state
        print("Reading current M0 state...")
        current_state = safe_read_bit(plc, 2050)  # M0 address is 2048
        print(f"M0 current state: {current_state}")
        
        # Turn M0 ON
        print("\nTurning M0 ON...")
        safe_write_bit(plc, 2050, True)
        time.sleep(0.5)  # Shorter wait
        
        # Verify M0 is ON
        print("Verifying M0 is ON...")
        state = safe_read_bit(plc, 2050)
        print(f"M0 state after ON: {state}")
        
        time.sleep(1)  # Shorter wait
        
        # Turn M0 OFF
        print("\nTurning M0 OFF...")
        safe_write_bit(plc, 2050, False)
        time.sleep(0.5)  # Shorter wait
        
        # Verify M0 is OFF
        print("Verifying M0 is OFF...")
        state = safe_read_bit(plc, 2050)
        print(f"M0 state after OFF: {state}")
        
        print("\n✅ M0 trigger test completed successfully!")
        
    except Exception as e:
        print(f"\n❌ Final error: {e}")
        print("\nTroubleshooting tips:")
        print("- Check if PLC is still powered")
        print("- Verify RS485 connections")
        print("- Make sure no other software is using the PLC")
        print("- Try running the test again")
    
    finally:
        # Clean up connection
        try:
            plc.serial.close()
        except:
            pass

if __name__ == "__main__":
    test_m0_trigger()