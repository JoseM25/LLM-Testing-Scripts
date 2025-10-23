#!/usr/bin/bash


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up C# "
printf "%100s" " " | tr ' ' '-'
echo ""
sudo apt-get update && \
  sudo apt-get install -y dotnet6 && \
  sudo apt-get install -y zip


cd /usr/local
printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up Go "
printf "%100s" " " | tr ' ' '-'
sudo apt install golang-go


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up Java "
printf "%100s" " " | tr ' ' '-'
echo ""
sudo apt install default-jdk


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up JavaScript "
printf "%100s" " " | tr ' ' '-'
echo ""
sudo apt install curl
curl https://raw.githubusercontent.com/creationix/nvm/master/install.sh | bash
source ~/.bashrc
sudo apt install npm
nvm install 16.10.0
node -e "console.log('Running Node.js ' + process.version)"
npm install -g lodash
npm i --save lodash


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up Kotlin "
printf "%100s" " " | tr ' ' '-'
echo ""
sudo apt install zip
sudo apt install unzip
curl -s https://get.sdkman.io | bash
export SDKMAN_DIR="$HOME/.sdkman"
[[ -s "$HOME/.sdkman/bin/sdkman-init.sh" ]] && source "$HOME/.sdkman/bin/sdkman-init.sh"
sdk install kotlin


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up Perl "
printf "%100s" " " | tr ' ' '-'
echo ""
perl -MCPAN -e 'install Data::Compare'


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up php "
printf "%100s" " " | tr ' ' '-'
echo ""
sudo apt install software-properties-common ca-certificates lsb-release apt-transport-https
sudo add-apt-repository ppa:ondrej/php
sudo apt update
sudo apt install php8.0
sudo apt install -y php8.0-mysql php8.0-common php8.0-curl php8.0-mbstring php8.0-gd php8.0-bcmath php8.0-xml php8.0-fpm php8.0-intl php8.0-zip php-pear


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up python "
printf "%100s" " " | tr ' ' '-'
echo ""
sudo apt install python3
sudo apt install python3-pip


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up Ruby "
printf "%100s" " " | tr ' ' '-'
echo ""
sudo apt update
sudo apt install git curl libssl-dev libreadline-dev zlib1g-dev autoconf bison build-essential libyaml-dev libreadline-dev libncurses5-dev libffi-dev libgdbm-dev
curl -fsSL https://github.com/rbenv/rbenv-installer/raw/HEAD/bin/rbenv-installer | bash
echo 'export PATH="$HOME/.rbenv/bin:$PATH"' >> ~/.bashrc
echo 'eval "$(rbenv init -)"' >> ~/.bashrc
source ~/.bashrc
rbenv install 3.0.0
rbenv global 3.0.0


cd ~
printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up Scala "
printf "%100s" " " | tr ' ' '-'
echo ""
sudo apt-get install scala


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up Swift "
printf "%100s" " " | tr ' ' '-'
echo ""
swift_release="swift-5.10.1-RELEASE-ubuntu22.04.tar.gz"
swift_release_url="https://download.swift.org/swift-5.10.1-release/ubuntu2204/swift-5.10.1-RELEASE/${swift_release}"
sudo wget "$swift_release_url" && sudo tar -xzf "$swift_release" -C /usr/local && sudo rm "$swift_release"
export PATH="${PATH}:/usr/local/swift-5.10.1-RELEASE-ubuntu22.04/usr/bin"
echo 'export PATH="${PATH}:/usr/local/swift-5.10.1-RELEASE-ubuntu22.04/usr/bin:/usr/local/go/bin"' >> ~/.bashrc


printf "%100s" " " | tr ' ' '-'
echo ""
echo "setting up TypeScript "
printf "%100s" " " | tr ' ' '-'
echo ""
sudo npm install -g typescript


printf "%100s" " " | tr ' ' '-'
echo ""
echo 'Installation complete. Please start a new terminal session for changes to take place.'
printf "%100s" " " | tr ' ' '-'
echo ""
