import flask

app = flask.Flask(__name__)

@app.route("/hello", methods=["GET", "POST"])
def hello():
    return "Hello World!"

app.run(host="localhost", port=8080, debug=True)