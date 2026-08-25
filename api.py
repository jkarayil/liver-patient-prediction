from flask import Flask, jsonify
from supabase import create_client, Client

# -------------------------------
# SUPABASE CONFIG
# -------------------------------

SUPABASE_URL = "http://127.0.0.1:54321"

SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZS1kZW1vIiwicm9sZSI6ImFub24iLCJleHAiOjE5ODM4MTI5OTZ9.CRXP1A7WOeoJeXxjNni43kdQwgnWNReilDMblYTn_I0"

TABLE_NAME = "liverpatientdata"

# -------------------------------
# CONNECT
# -------------------------------

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

app = Flask(__name__)

@app.route("/record/<int:row_number>", methods=["GET"])
def get_record(row_number):

    try:

        response = supabase.table(TABLE_NAME).select("*").execute()

        data = response.data

        if len(data) == 0:
            return jsonify({
                "error": "No records found"
            }), 404

        if row_number > len(data):
            return jsonify({
                "error": "Invalid row number"
            }), 400

        record = data[row_number - 1]

        return jsonify(record)

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500

if __name__ == "__main__":
    app.run(debug=True)