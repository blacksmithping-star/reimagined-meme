const bar = document.querySelector(".progress");
let width = 0;

function fillBar() {
  if (width >= 100) return;
  width++;
  bar.style.width = width + "%";
  setTimeout(fillBar, 50);
}
fillBar();
