// update UI every 2 seconds
setInterval(() => {
    fetch('/data')
        .then(r => r.json())
        .then(d => {
            document.getElementById('caption').innerText = d.caption;
            document.getElementById('nav').innerText = d.nav;
        });
}, 2000);


// speak output
document.getElementById("speakBtn").onclick = () => {
    const text =
        document.getElementById('caption').innerText +
        ". " +
        document.getElementById('nav').innerText;

    speechSynthesis.speak(new SpeechSynthesisUtterance(text));
};
