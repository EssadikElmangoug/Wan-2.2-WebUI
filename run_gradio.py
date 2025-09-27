#!/usr/bin/env python3
"""
Simple launcher script for the Wan2.2 Gradio app.
"""

import sys
import os
import argparse

# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from gradio_app import create_interface

def main():
    parser = argparse.ArgumentParser(description="Launch Wan2.2 Gradio App")
    parser.add_argument("--host", type=str, default="0.0.0.0", 
                       help="Host to run the app on (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=7860, 
                       help="Port to run the app on (default: 7860)")
    parser.add_argument("--share", action="store_true", 
                       help="Create a public link (requires internet)")
    parser.add_argument("--debug", action="store_true", 
                       help="Enable debug mode")
    
    args = parser.parse_args()
    
    print("🎬 Starting Wan2.2 Gradio App...")
    print(f"📡 Server will be available at: http://{args.host}:{args.port}")
    if args.share:
        print("🌐 Public link will be generated (requires internet connection)")
    
    # Create and launch the interface
    interface = create_interface()
    interface.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        show_error=True,
        debug=args.debug
    )

if __name__ == "__main__":
    main()
